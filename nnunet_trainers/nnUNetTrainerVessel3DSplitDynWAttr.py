# nnUNetTrainerVessel3DSplitDynWAttr.py — 阶段 A1 (方案1): split 全配方 + 预归因图三带动态加权 + 在线带权选择
# 构成: ours+split (继承 nnUNetTrainerVessel3DSplitScreen, 原样; margin 家族默认 0=关闭——勘误后口径) + BandDynWAttrLoss 包装
#   带来源: 预处理 npz 的 seg 第 2 通道 (make_attr_maps.py 注入; lee 骨架点半径归类 + 最近骨架点归因,
#     评估端 eval_stratified_3d 同款口径: thin<1.5mm / med 1.5-3mm / thick>3mm 直径)。
#     取代已弃用的 _survive 深度带 (census_band_purity 判决: 逐体素深度带 75.9% 归因 thick, 不可救)。
#   带项: λ_dynw · Σ_b w_b·(1−dice_b), b ∈ {thin, med, thick}, 带局部软 dice, 梯度经 p_any 回传
#     ⚠️ 构念登记 (2026-10-16 代码审查): 带软 dice = 2r/(1+r) 召回式 (r=带内预测概率和/带体积),
#     对带内过分割零惩罚 (概率铺满整带得满分) —— 有意设计: 带项=定向召回推力, 管径保真由 base
#     DC+CE 兜底、工作点由 λ 刻度平衡 (λ 剂量曲线实测: 召回与管径代价随 λ 同向单调)。
#   权重: DWA 率基 (Liu et al., CVPR 2019) w_b ∝ exp(r_b/T), r_b = L_b(t)/max(L_b(t−1), floor), 限幅 3.0;
#     防震两道: ①率分母地板 dynw_loss_floor (后期带损失变小比值噪声化) ②权重单轮变化限幅 dynw_dw_cap
#     (单轮噪声空跳 → 限速后最坏是慢漂移)。限速后 Σw/3 允许 ±dw_cap 级漂移 (预算近似恒定)。
#   在线选择层: 验证折 patch 级带 dice (no_grad 累计, epoch 0 起), 冻结选择权重 thin:med:thick = 3:2:1,
#     分数 = Σ w_sel_b·d̄_b / Σ w_sel_b, 超历史最优存 checkpoint_wbest.pth (save-on-improve, 1 轮粒度)。
#     ⚠️ wbest 分数 = 三带召回质量加权和 (与上方带项同构念), 非保真质量 —— 选点系统性偏召回端
#     工作点 (wbest(ep137)=SR 级召回点即此偏置的体现); 不可与评估端管径归因 dice_thin (对称 F1)
#     互译, 消融解读时须带此限定。
# 纪律: ①梯度反馈只来自训练侧; 验证折只做模型选择 (与 nnU-Net checkpoint_best 同性质), 测试集不进任何选择;
#   ②选择权重 (3/2/1, 冻结) ≠ 训练动态权重 w (消融分离); ③加性辅助项, base/差分/split 不动 (margin 家族默认 0);
#   ④内层只喂 seg 通道 0 (attr 通道在 wrapper 内拦截, CE/DC 所见与不加 wrapper 时逐比特一致);
#   ⑤每 10 epoch 快照 (离线精选层: select_checkpoint.py 的燃料)
import math
import os

import torch
from torch import nn

# 父类链双布局兼容: 新模块化布局 (liver3d 唯一事实来源) 优先; 回落云端六臂时代合并文件
# (云端早期部署把全部 trainer 类放在 nnUNetTrainerVessel3D.py 内, 无独立 Split 模块)。
# PARENT_SOURCE 会打进训练日志, 便于核对臂的父类版本出处。
try:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerVessel3DSplit import (
        nnUNetTrainerVessel3DSplitScreen,
    )
    PARENT_SOURCE = "nnUNetTrainerVessel3DSplit"
except ImportError:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerVessel3D import (
        nnUNetTrainerVessel3DSplitScreen,
    )
    PARENT_SOURCE = "nnUNetTrainerVessel3D (合并文件)"

BANDS = ('thin', 'med', 'thick')
BAND_ID = {'thin': 1, 'med': 2, 'thick': 3}   # 归因图取值 (0=背景)


class BandDynWAttrLoss(nn.Module):
    """包装 split 的 MultiTaskLoss; 带掩码读 seg 第 2 通道归因图 (评估端同源语义)."""

    def __init__(self, inner, lam=0.25, T=2.0, smooth=1e-5, dw_cap=0.15, loss_floor=0.05):
        super().__init__()
        self.inner = inner                    # MultiTaskLoss (ours+split, 含 warmup 门; margin 家族默认 0)
        self.lam = lam
        self.T = T                            # DWA 温度
        self.smooth = smooth
        self.dw_cap = dw_cap                  # 权重单轮变化限幅
        self.loss_floor = loss_floor          # 率分母地板
        self.dynw_enabled = False             # trainer 按 epoch 设置 (warmup 后启用带项)
        self.w = {b: 1.0 for b in BANDS}      # 当前训练权重
        self._dice_sum = {b: 0.0 for b in BANDS}
        self._dice_n = {b: 0 for b in BANDS}
        self._val_dice_sum = {b: 0.0 for b in BANDS}
        self._val_dice_n = {b: 0 for b in BANDS}

    def reset_epoch_stats(self):
        self._dice_sum = {b: 0.0 for b in BANDS}
        self._dice_n = {b: 0 for b in BANDS}
        self._val_dice_sum = {b: 0.0 for b in BANDS}
        self._val_dice_n = {b: 0 for b in BANDS}

    def set_weights(self, w):
        self.w = {b: float(w[b]) for b in BANDS}

    def pop_epoch_means(self):
        """训练侧各带平均 dice (空带=None) 并清零累计器. on_epoch_end 调用."""
        means = {b: (self._dice_sum[b] / self._dice_n[b] if self._dice_n[b] else None)
                 for b in BANDS}
        self._dice_sum = {b: 0.0 for b in BANDS}
        self._dice_n = {b: 0 for b in BANDS}
        return means

    def pop_val_means(self):
        """验证侧各带平均 dice (空带=None) 并清零累计器. on_epoch_end 调用 (在线选择层)."""
        means = {b: (self._val_dice_sum[b] / self._val_dice_n[b] if self._val_dice_n[b] else None)
                 for b in BANDS}
        self._val_dice_sum = {b: 0.0 for b in BANDS}
        self._val_dice_n = {b: 0 for b in BANDS}
        return means

    @staticmethod
    def _split_target(target):
        """切通道: 内层只看 seg 通道 0; 归因通道 1 留给带项 (B,1,...) 形状保持."""
        if isinstance(target, (list, tuple)):
            tgt0 = target[0]
            attr0 = tgt0[:, 1:2] if tgt0.ndim >= 2 and tgt0.shape[1] >= 2 else None
            return [t[:, :1] for t in target], attr0
        attr0 = target[:, 1:2] if target.ndim >= 2 and target.shape[1] >= 2 else None
        return target[:, :1], attr0

    def forward(self, net_output, target):
        target_seg, attr0 = self._split_target(target)
        total = self.inner(net_output, target_seg)
        if attr0 is None:
            return total
        if torch.is_grad_enabled() and not self.dynw_enabled:
            return total                      # warmup 期训练前向短路; 验证侧 (no_grad) 仍累计
        # 取 stage-0 seg 张量 —— 两级解包: split 臂网络训练期返回 (ds_list, union头, cls头),
        # net_output[0] 是 DS 列表, 还要再 [0]; 纯 DS 网络是 list; eval 期 heads 不激活同 list。
        out = net_output[0] if isinstance(net_output, (list, tuple)) else net_output
        out0 = out[0] if isinstance(out, (list, tuple)) else out
        with torch.no_grad():                 # 带掩码 = 归因图常量 (detach 不变量)
            masks = {b: (attr0 == BAND_ID[b]) for b in BANDS}
        prob = torch.softmax(out0, dim=1)
        p_any = 1.0 - prob[:, 0:1]            # 带梯度 (band 项梯度经此回传)
        dices = {}
        for b in BANDS:
            m = masks[b]
            n = m.sum()
            if n > 0:
                s = (p_any * m).sum()
                d_b = (2.0 * s + self.smooth) / (n + s + self.smooth)
                dices[b] = d_b
                if torch.is_grad_enabled():   # 梯度反馈只来自训练侧
                    self._dice_sum[b] += float(d_b)
                    self._dice_n[b] += 1
                else:                         # 验证侧: 在线选择层信号, epoch 0 起累计
                    self._val_dice_sum[b] += float(d_b)
                    self._val_dice_n[b] += 1
        if not self.dynw_enabled or not dices:
            return total
        band_term = 0.0
        for b, d_b in dices.items():
            band_term = band_term + self.w[b] * (1.0 - d_b)
        return total + self.lam * band_term


def install_tp_fp_guard():
    """防线②: get_tp_fp_fn_tn 形状守卫 —— validation_step 的伪 dice 绕过 self.loss 消费双通道
    target, 内部对 target 整体 scatter_, 归因值 3 越界。y 双通道而 x 不是时取通道 0。
    幂等 (重复调用返回 False); 只动 nnunetv2 运行时模块属性, 不改源码文件。"""
    import nnunetv2.training.nnUNetTrainer.nnUNetTrainer as _nt
    if getattr(_nt.get_tp_fp_fn_tn, '_dynwattr_safe', False):
        return False
    _orig_tp = _nt.get_tp_fp_fn_tn

    def _tp_safe(x, y, *a, **k):
        if torch.is_tensor(y) and y.dim() == x.dim() and y.shape[1] == 2 and x.shape[1] != 2:
            y = y[:, :1]
        return _orig_tp(x, y, *a, **k)

    _tp_safe._dynwattr_safe = True
    _nt.get_tp_fp_fn_tn = _tp_safe
    return True


class nnUNetTrainerVessel3DSplitDynWAttrScreen(nnUNetTrainerVessel3DSplitScreen):
    """阶段 A1 筛选臂 (方案1): 预归因图三带动态加权 + 在线带权选择层. 300ep / warmup 30.
    每 10 epoch 快照 checkpoint_e*.pth (离线精选层); checkpoint_wbest.pth = 在线带权冠军."""

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        print(f"[DynWAttr] parent = {PARENT_SOURCE}")   # 父类出处进日志, 便于核对版本
        # ── 双通道 seg 防线②: validation_step 伪 dice 的双通道 target 越界 (详见 install_tp_fp_guard)
        if install_tp_fp_guard():
            print("[DynWAttr] get_tp_fp_fn_tn 已加双通道守卫 (validation_step 伪 dice 防线②)")
        self.dynw_lam = 0.25       # 带项整体系数
        self.dynw_T = 2.0          # DWA 温度
        self.dynw_warmup = 30      # 与 ours warmup 同步启用 (margin 无独立 warmup——随 ours 门控, 家族默认 0)
        self.dynw_dw_cap = 0.15    # 防震①: 权重单轮变化限幅
        self.dynw_loss_floor = 0.05  # 防震②: 率分母地板
        self.snapshot_every = 10
        self.snapshot_start_epoch = 150   # 快照起始轮 (1-based 已完成轮数); 之前只做热身, 快照留给选择端
        self.snapshot_dirname = 'snapshots'  # fold_0 下专用子文件夹 (不与 best/wbest/final 并列)
        self.w_sel = {'thin': 3.0, 'med': 2.0, 'thick': 1.0}  # 选择权重 (冻结预注册) ≠ 训练 w
        self._wbest_score = float('-inf')
        self._band_loss_hist = {b: [] for b in BANDS}

    def _build_loss(self):
        super()._build_loss()      # self.loss = MultiTaskLoss (split 全配方)
        self.loss = BandDynWAttrLoss(self.loss, lam=self.dynw_lam, T=self.dynw_T,
                                     dw_cap=self.dynw_dw_cap, loss_floor=self.dynw_loss_floor)
        return self.loss

    def on_epoch_start(self):
        super().on_epoch_start()   # Vessel3DLoss.on_epoch_start 的 isinstance 检查在 wrapper 下
        # 失效, 因此这里显式直设内层 warmup 门 (关键, 勿删)
        self.loss.inner.enabled = self.current_epoch >= self.ours_warmup
        self.loss.dynw_enabled = self.current_epoch >= self.dynw_warmup
        self.loss.reset_epoch_stats()

    def _update_dynw_weights(self, means):
        """DWA 率基 + 两道防震 (分母地板 + 权重限速). 新权重作用于下一轮."""
        for b in BANDS:
            if means[b] is not None:
                self._band_loss_hist[b].append(1.0 - means[b])
        if not all(len(self._band_loss_hist[b]) >= 2 for b in BANDS):
            return
        r = {b: min(self._band_loss_hist[b][-1] /
                    max(self._band_loss_hist[b][-2], self.dynw_loss_floor), 3.0)
             for b in BANDS}
        w_t = {b: math.exp(r[b] / self.dynw_T) for b in BANDS}
        mean_w = sum(w_t.values()) / 3.0
        w_t = {b: w_t[b] / mean_w for b in BANDS}
        w_new = {b: self.loss.w[b] + max(-self.dynw_dw_cap,
                                         min(self.dynw_dw_cap, w_t[b] - self.loss.w[b]))
                 for b in BANDS}
        self.loss.set_weights(w_new)
        msg = (f"[dynW] ep{self.current_epoch}: dice thin={means['thin']:.4f} "
               f"med={means['med']:.4f} thick={means['thick']:.4f} → "
               f"w thin={w_new['thin']:.3f} med={w_new['med']:.3f} thick={w_new['thick']:.3f}")
        if getattr(self, 'log_file', None) is not None:
            self.print_to_log_file(msg)
        else:
            print(msg)

    def _maybe_save_wbest(self, val_means):
        """在线带权选择层: 冻结权重 3/2/1 的验证折带 dice 分数, save-on-improve (1 轮粒度)."""
        num = den = 0.0
        for b in BANDS:
            if val_means[b] is not None:
                num += self.w_sel[b] * val_means[b]
                den += self.w_sel[b]
        if den == 0.0:
            return
        score = num / den
        if score > self._wbest_score:
            self._wbest_score = score
            # ⚠️ 必须传完整路径: save_checkpoint 原样使用 filename, 裸文件名会写到进程启动目录
            self.save_checkpoint(os.path.join(self.output_folder, 'checkpoint_wbest.pth'))
            msg = f"[wbest] ep{self.current_epoch}: val wdice={score:.4f} (new best) → checkpoint_wbest.pth"
        else:
            msg = f"[wbest] ep{self.current_epoch}: val wdice={score:.4f} (best {self._wbest_score:.4f})"
        if getattr(self, 'log_file', None) is not None:
            self.print_to_log_file(msg)
        else:
            print(msg)

    def on_epoch_end(self):
        super().on_epoch_end()
        val_means = self.loss.pop_val_means()
        if any(v is not None for v in val_means.values()):
            self._maybe_save_wbest(val_means)
        if self.loss.dynw_enabled:
            self._update_dynw_weights(self.loss.pop_epoch_means())
        if (self.current_epoch + 1) % self.snapshot_every == 0 \
                and (self.current_epoch + 1) >= self.snapshot_start_epoch:
            snap_dir = os.path.join(self.output_folder, self.snapshot_dirname)
            os.makedirs(snap_dir, exist_ok=True)
            self.save_checkpoint(os.path.join(
                snap_dir, f'checkpoint_e{self.current_epoch:03d}.pth'))
