# nnUNetTrainerVessel3D.py — 3D 肝血管: 断桥优先差分加权 (v3 机制的 3D 移植)
# 与 2D 版 nnUNetTrainerDECLOursV2 的差异 (详见 LIVER3D_PLAN.md §5):
#   1) SoftSkel3D: 轴分离腐蚀核 k=3 (CT 各向异性, z 向血管常 1–2 体素厚, k=5 会腐蚀掉细结构)
#   2) 摘除 DECL 基座: patch 边界截断产生假端点, DECL 端点统计在 3D patch 下语义不成立
#   3) DS-aware: 保留 deep supervision, ours 项只作用于最高分辨率头 (stage-0)
#   4) 多类血管: 门静脉/肝静脉 (VSNet 重标注, 默认标签 1/2) 逐类独立算骨架差分后求和,
#      CE map 为全类交叉熵 —— 两棵血管树拓扑独立, 合并骨架会混淆各自的断桥/末梢
#   5) skel_iter 40→20, warm-up 按 epoch 比例重标定 (1000ep→100 / 300ep→30)
import torch
import torch.nn.functional as F
from torch import nn
from nnunetv2.training.nnUNetTrainer.nnUNetTrainer import nnUNetTrainer


class SoftSkel3D(nn.Module):
    """clDice 式 3D 软骨架. 腐蚀用轴分离核 (3,1,1)/(1,3,1)/(1,1,3)——
    各向异性体素下避免官方 3D 实现 (k=5) 把细血管整段腐蚀掉."""
    def __init__(self, num_iter=20):
        super().__init__()
        self.num_iter = num_iter

    def soft_erode(self, img):
        p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)

    def soft_dilate(self, img):
        return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))

    def soft_open(self, img):
        return self.soft_dilate(self.soft_erode(img))

    def forward(self, img):
        img1 = self.soft_open(img)
        skel = F.relu(img - img1)
        for _ in range(self.num_iter):
            img = self.soft_erode(img)
            img1 = self.soft_open(img)
            delta = F.relu(img - img1)
            skel = skel + F.relu(delta - skel * delta)
        return skel


class Vessel3DLoss(nn.Module):
    """base (可含 DeepSupervisionWrapper, 全权透传) + λ·断桥优先差分加权 CE.

    差分/权重全部 no_grad: 只决定"在哪里学", 不污染梯度方向 (与 2D v3 逐行对应):
      d_rec = relu(S_GT_vessel · (1 − dilate(S_pred_vessel, r)))
      断口 (紧邻预测 ×beta_bridge) / 末梢 (远离预测 ×beta_far) 二分后各自膨胀 d, 有界 W.
    ours 项只打最高分辨率头: DS 开启时 net_output/target 为 list, 取 [0].
    空 GT patch: skel_gt=0 → d_rec=0 → W=0, 自动无贡献, 无需特判.
    """
    def __init__(self, base, lam=1.0, r=3, d=3, beta_bridge=4.0, beta_far=1.0,
                 bridge_radius=5, skel_iter=20, vessel_labels=(1, 2),
                 margin=0.0, lam_margin=0.0):
        super().__init__()
        self.base = base
        self.lam = lam
        self.r = r
        self.d = d
        self.beta_bridge = beta_bridge
        self.beta_far = beta_far
        self.bridge_radius = bridge_radius
        self.skel = SoftSkel3D(skel_iter)
        self.vessel_labels = tuple(vessel_labels)   # 逐类骨架差分; 单血管类数据传 (1,)
        self.margin = margin          # 骨架 Margin 项: GT 骨架处该类概率目标下限 (0=关闭)
        self.lam_margin = lam_margin  # margin 项强度
        self.enabled = False   # warm-up 开关, 由 trainer 按 epoch 设置

    def _dilate(self, x, rad):
        # 体素语义的各向同性膨胀; 各向异性修正 (conv3d 椭球核) 为可选后续项, 见 PLAN §5-5
        return F.max_pool3d(x, kernel_size=2 * rad + 1, stride=1, padding=rad)

    def forward(self, net_output, target):
        if isinstance(net_output, (list, tuple)):
            base = self.base(net_output, target)
            out0, tgt0 = net_output[0], target[0]
        else:
            base = self.base(net_output, target)
            out0, tgt0 = net_output, target
        if not self.enabled:
            return base
        prob_all = torch.softmax(out0, dim=1)           # 带梯度; no_grad 内的使用自动不追踪
        with torch.no_grad():
            W = None
            skel_gts = []
            for lab in self.vessel_labels:                  # 逐类差分后求和 (每类 W 有界 β_b+β_f)
                gt_c = (tgt0[:, 0:1] == lab).float()        # (B,1,D,H,W)
                pr_c = prob_all[:, lab:lab + 1]
                skel_gt = self.skel(gt_c)
                skel_gts.append(skel_gt)
                skel_pred = self.skel(pr_c)
                d_rec = torch.relu(skel_gt * (1.0 - self._dilate(skel_pred, self.r)))
                near = self._dilate(pr_c, self.bridge_radius)   # 断口: 紧邻该类现有预测
                w_bridge = d_rec * near
                w_far = d_rec * (1.0 - near)                    # 末梢: 远离该类一切预测
                Wc = (self.beta_bridge * self._dilate(w_bridge, self.d)
                      + self.beta_far * self._dilate(w_far, self.d))
                W = Wc if W is None else W + Wc
        ce_map = F.cross_entropy(out0, tgt0[:, 0].long(), reduction="none")[:, None]
        ours_term = (W * ce_map).mean()
        total = base + self.lam * ours_term
        # ── 骨架 Margin 项 (默认关闭): 把 GT 骨架处该类概率推至 ≥ margin.
        #    依据: CE 在判决线 0.5 附近梯度饱和, 3D 细骨架概率沿骨架震荡(串珠),
        #    滞后阈值筛选已证实; margin 提供 0.5→margin 的持续推力, 从训练端根治.
        if self.lam_margin > 0 and self.margin > 0:
            margin_term = 0.0
            for i, lab in enumerate(self.vessel_labels):
                skel_c = skel_gts[i]                        # 常量掩码 (no_grad 内算得, 无梯度)
                pc = prob_all[:, lab:lab + 1]
                margin_term = margin_term + (skel_c * F.relu(self.margin - pc)).mean()
            total = total + self.lam_margin * margin_term
        return total


class nnUNetTrainerVessel3D(nnUNetTrainer):
    """正式 3D 协议: 默认 epochs (1000) / 保留 deep supervision / warm-up 100 (≈2D 版 10% 比例)."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        # 注意: 不关闭 enable_deep_supervision (与 2D 协议的关键差异, 见 PLAN §2-4)
        self.ours_lambda = 1.0
        self.ours_r = 3
        self.ours_d = 3
        self.ours_beta_bridge = 4.0
        self.ours_beta_far = 1.0
        self.ours_bridge_radius = 5
        self.skel_iter = 20
        self.vessel_labels = (1, 2)   # VSNet 重标注: 门静脉/肝静脉 (以抽查/reannotated.zip 实际取值为准)
        self.ours_margin = 0.0        # 骨架 Margin 项 (0=关闭, 与已验证行为完全一致)
        self.ours_lam_margin = 0.0
        self.ours_warmup = 100

    def _build_loss(self):
        base = super()._build_loss()   # DS 开启时为 DeepSupervisionWrapper, 由 Vessel3DLoss 透传
        self.loss = Vessel3DLoss(
            base, lam=self.ours_lambda, r=self.ours_r, d=self.ours_d,
            beta_bridge=self.ours_beta_bridge, beta_far=self.ours_beta_far,
            bridge_radius=self.ours_bridge_radius, skel_iter=self.skel_iter,
            vessel_labels=self.vessel_labels,
            margin=self.ours_margin, lam_margin=self.ours_lam_margin)
        return self.loss

    def on_epoch_start(self):
        super().on_epoch_start()
        if hasattr(self, 'loss') and isinstance(self.loss, Vessel3DLoss):
            self.loss.enabled = self.current_epoch >= self.ours_warmup


class nnUNetTrainerVessel3DScreen(nnUNetTrainerVessel3D):
    """筛选协议: 300 epochs / warm-up 30. 出方向用这个; 正式数字用 nnUNetTrainerVessel3D."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.ours_warmup = 30


class nnUNetTrainerBaseline3DScreen(nnUNetTrainer):
    """筛选协议 baseline: 300 epochs / 保留 DS / 纯默认 DC+CE.
    与 nnUNetTrainerVessel3DScreen 同 epoch 预算, 保证两臂对比公平."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300


class nnUNetTrainerVessel3DMargin(nnUNetTrainerVessel3D):
    """正式协议 + 骨架 Margin 项: GT 骨架处概率推至 ≥0.7 (对付亚阈值串珠).
    筛选证据: 统一滞后协议下 ours b0err 5.42 vs base 6.45 (Wilcoxon p=0.013),
    margin 从训练端把骨架概率推离判决线, 目标是单阈值口径下 b0err 也直接改善."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.ours_margin = 0.7
        self.ours_lam_margin = 0.25


class nnUNetTrainerVessel3DMarginScreen(nnUNetTrainerVessel3DMargin):
    """筛选协议 + Margin: 300 epochs / warm-up 30. 先跑这个验证 margin 增益方向, 再上 1000ep."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.ours_warmup = 30
