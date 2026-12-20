# nnUNetTrainerVessel3DSplit.py — 方向 2: AVDNet 式任务分解 (VSNet 式多任务实现)
# 动机 (cross_tree_leakage.py 实测): covered 口径跨树泄漏率 ~10-12% (每 10 个检出中心线点
#   有 1 个贴在错误的树上), 与 AVDNet hard set 量级一致 → 立项任务分解。
# 设计 (最低风险路径):
#   保留原 3 类输出头 (推理零改动 + DS 不变), 在最高分辨率解码器特征上加两个辅助头:
#     · union_head: 血管并集分割 (bg vs 并集, Dice+BCE)         —— 对应 AVDNet CVSB
#     · cls_head  : HV/PV 二分类, loss 只在 GT 前景内计算        —— 对应 AVDNet AVCB 核心设计
#   辅助头作为表征注入 (VSNet 多任务哲学: 推理时只用主头), 自 epoch 0 常开;
#   主损失完全继承 Vessel3DLoss (差分继承; margin 项家族默认 0=关闭——勘误后口径)。
import torch
import torch.nn.functional as F
from torch import nn

from nnunetv2.training.nnUNetTrainer.nnUNetTrainerVessel3D import (
    nnUNetTrainerVessel3D,
    Vessel3DLoss,
)


class UNetWithMultiTaskHeads(nn.Module):
    """包装网络: 主输出不变; 训练时额外返回 (union_logits, cls_logits)."""

    def __init__(self, net, patch_size, num_input_channels):
        super().__init__()
        self.net = net
        self._feat = None
        self.union_head = None
        self.cls_head = None
        if not hasattr(net, "decoder") or not hasattr(net.decoder, "stages"):
            raise RuntimeError(
                "UNetWithMultiTaskHeads 需要 net.decoder.stages 结构; 请打印网络确认属性名")
        self._hook = net.decoder.stages[-1].register_forward_hook(self._hook_fn)
        with torch.no_grad():                       # 构建期探针: 自动获取特征通道数
            was_training = net.training
            net.eval()
            self.net(torch.zeros((1, num_input_channels, *patch_size)))
            net.train(was_training)
        in_ch = self._feat.shape[1]
        self.union_head = nn.Sequential(
            nn.Conv3d(in_ch, 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(8, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(8, 1, kernel_size=1))          # 输出 logits, sigmoid 在损失内
        self.cls_head = nn.Sequential(
            nn.Conv3d(in_ch, 8, kernel_size=3, padding=1),
            nn.InstanceNorm3d(8, affine=True),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(8, 2, kernel_size=1))          # 2 通道: HV / PV

    def _hook_fn(self, module, inp, out):
        self._feat = out[0] if isinstance(out, (tuple, list)) else out

    def __getattr__(self, name):
        # 属性透传: trainer 需要访问 net.decoder 等结构 (如 set_deep_supervision_enabled);
        # 先走 nn.Module 的参数/子模块解析, 失败再代理到内层网络
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.net, name)

    def forward(self, x):
        out = self.net(x)
        if self.training and self.union_head is not None and self._feat is not None:
            u = self.union_head(self._feat)
            c = self.cls_head(self._feat)
            return out, u, c
        return out


class MultiTaskLoss(Vessel3DLoss):
    """Vessel3DLoss + 并集分割辅助损失 + 前景内 HV/PV 分类辅助损失 (epoch 0 常开)."""

    def __init__(self, base, lam_union=0.5, lam_cls=0.5, **kw):
        super().__init__(base, **kw)
        self.lam_union = lam_union
        self.lam_cls = lam_cls

    def forward(self, net_output, target):
        if isinstance(net_output, tuple) and len(net_output) == 3:
            seg_out, u_logits, c_logits = net_output
        else:
            seg_out, u_logits, c_logits = net_output, None, None
        total = super().forward(seg_out, target)
        if u_logits is None:
            return total
        tgt0 = target[0] if isinstance(target, (list, tuple)) else target
        with torch.no_grad():
            gt_u = (tgt0[:, 0:1] > 0).float()            # 并集前景
        # ── 并集分割头: Dice + BCE ──
        u_prob = torch.sigmoid(u_logits)
        dice_u = 1 - (2 * (u_prob * gt_u).sum() + 1e-5) / \
                     ((u_prob + gt_u).sum() + 1e-5)
        bce_u = F.binary_cross_entropy_with_logits(u_logits, gt_u)
        # ── 前景内分类头: HV=0 / PV=1, 只在 GT 并集体素上算 CE ──
        cls_idx = (tgt0[:, 0:1] == self.vessel_labels[1]).long()   # PV→1, 其余(含HV)→0
        ce_map = F.cross_entropy(c_logits, cls_idx[:, 0], reduction="none")[:, None]
        n_fg = gt_u.sum().clamp(min=1.0)
        ce_cls = (ce_map * gt_u).sum() / n_fg
        return total + self.lam_union * (dice_u + bce_u) + self.lam_cls * ce_cls


class nnUNetTrainerVessel3DSplit(nnUNetTrainerVessel3D):
    """正式协议 + 双辅助头任务分解 (1000ep / warm-up 100; 主损失继承 Vessel3DLoss 差分, margin 家族默认 0=关闭)."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.lam_union = 0.5
        self.lam_cls = 0.5

    @staticmethod
    def build_network_architecture(plans_manager, configuration_manager,
                                   num_input_channels, num_output_channels,
                                   enable_deep_supervision=True):
        net = nnUNetTrainerVessel3D.build_network_architecture(
            plans_manager, configuration_manager, num_input_channels,
            num_output_channels, enable_deep_supervision)
        return UNetWithMultiTaskHeads(
            net, patch_size=configuration_manager.patch_size,
            num_input_channels=num_input_channels)

    def _build_loss(self):
        base = super(nnUNetTrainerVessel3D, self)._build_loss()  # 默认 DC+CE (DS wrapper)
        self.loss = MultiTaskLoss(
            base, lam=self.ours_lambda, r=self.ours_r, d=self.ours_d,
            beta_bridge=self.ours_beta_bridge, beta_far=self.ours_beta_far,
            bridge_radius=self.ours_bridge_radius, skel_iter=self.skel_iter,
            vessel_labels=self.vessel_labels,
            margin=self.ours_margin, lam_margin=self.ours_lam_margin,
            lam_union=self.lam_union, lam_cls=self.lam_cls)
        return self.loss


class nnUNetTrainerVessel3DSplitScreen(nnUNetTrainerVessel3DSplit):
    """筛选协议: 300 epochs / warm-up 30. 验证任务分解对跨树泄漏率与 sens_thin 的增量."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 300
        self.ours_warmup = 30
