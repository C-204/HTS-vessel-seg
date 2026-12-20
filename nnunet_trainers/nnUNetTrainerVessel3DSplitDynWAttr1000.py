# nnUNetTrainerVessel3DSplitDynWAttr1000.py — wtdice 正式 1000ep 版 (λ 刻度臂的正式协议对应)
# 与 Screen(300ep) 的差异 (全部按正式协议比例重标定, 机制零改动):
#   num_epochs 300→1000; ours/dynw warmup 30→100 (同步 Vessel3D 正式协议);
#   快照 every 10→25 / start 150→250 (1000ep 共 31 份 ≈7.6GB, 选择端网格密度足够)。
# λ=0.10 臂 = nnUNetTrainerVessel3DSplitWtdiceL10 (dynw_lam 覆盖, 唯一配方变量)。
import math

import torch

try:
    from nnunetv2.training.nnUNetTrainer.nnUNetTrainerVessel3DSplitDynWAttr import (
        nnUNetTrainerVessel3DSplitDynWAttrScreen,
    )
    PARENT_SOURCE = "DynWAttrScreen(300ep 基类)"
except ImportError:
    raise SystemExit("DynWAttr trainer 未部署")


class nnUNetTrainerVessel3DSplitDynWAttr(nnUNetTrainerVessel3DSplitDynWAttrScreen):
    """wtdice 正式协议 1000ep (λ=0.25 默认)."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self.num_epochs = 1000
        self.ours_warmup = 100
        self.dynw_warmup = 100
        self.snapshot_every = 25
        self.snapshot_start_epoch = 250


class nnUNetTrainerVessel3DSplitWtdiceL10(nnUNetTrainerVessel3DSplitDynWAttr):
    """λ=0.10 主方法臂 1000ep: 唯一配方变量 dynw_lam=0.10."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        print(f"[WtdiceL10-1000] parent = {PARENT_SOURCE}")
        self.dynw_lam = 0.10


class nnUNetTrainerVessel3DSplitDynWAttrV2(nnUNetTrainerVessel3DSplitDynWAttr):
    """机制 v2 (2026-10-13 用户观察驱动): 率计算改用带损失 EMA(α=0.3) —
    训练后期三带进千分位噪声平台期, v1 的逐轮率比对噪声响应导致权重空转游走
    (实测 thick ±0.02 往复对应 dice ±0.003 噪声); EMA 天然滤噪且自适应各带噪声水平,
    免手工死区标定。限速/分母地板/warmup 全保留。"""
    EMA_ALPHA = 0.3

    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        self._ema = {b: None for b in ('thin', 'med', 'thick')}
        self._ema_prev = {b: None for b in ('thin', 'med', 'thick')}

    def _update_dynw_weights(self, means):
        """DWA-EMA v2: 率 r_b = Ē_b(t)/max(Ē_b(t−1), floor) (Ē=EMA of L_b); 限速保留."""
        for b in ('thin', 'med', 'thick'):
            if means[b] is not None:
                L = 1.0 - means[b]
                self._ema_prev[b] = self._ema[b]
                self._ema[b] = L if self._ema[b] is None else \
                    self.EMA_ALPHA * L + (1 - self.EMA_ALPHA) * self._ema[b]
        if any(self._ema_prev[b] is None for b in ('thin', 'med', 'thick')):
            return                                   # EMA 历史 <2 轮, 权重不动
        r = {b: min(self._ema[b] / max(self._ema_prev[b], self.dynw_loss_floor), 3.0)
             for b in ('thin', 'med', 'thick')}
        w_t = {b: math.exp(r[b] / self.dynw_T) for b in ('thin', 'med', 'thick')}
        mean_w = sum(w_t.values()) / 3.0
        w_t = {b: w_t[b] / mean_w for b in w_t}
        w_new = {b: self.loss.w[b] + max(-self.dynw_dw_cap,
                                         min(self.dynw_dw_cap, w_t[b] - self.loss.w[b]))
                 for b in ('thin', 'med', 'thick')}
        self.loss.set_weights(w_new)
        msg = (f"[dynW-v2] ep{self.current_epoch}: ema thin={self._ema['thin']:.4f} "
               f"med={self._ema['med']:.4f} thick={self._ema['thick']:.4f} → "
               f"w thin={w_new['thin']:.3f} med={w_new['med']:.3f} thick={w_new['thick']:.3f}")
        if getattr(self, 'log_file', None) is not None:
            self.print_to_log_file(msg)
        else:
            print(msg)


class nnUNetTrainerVessel3DSplitWtdiceL10V2(nnUNetTrainerVessel3DSplitDynWAttrV2):
    """λ=0.10 主方法臂 1000ep (机制 v2-EMA): 唯一配方变量 dynw_lam=0.10."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        print(f"[WtdiceL10V2-1000] parent = DynWAttrV2 (EMA)")
        self.dynw_lam = 0.10


class nnUNetTrainerVessel3DSplitWtdiceL10V2Screen(nnUNetTrainerVessel3DSplitWtdiceL10V2):
    """V2-EMA 的 300ep 筛选版 (2026-10-14 用户要求先验证): 与 wtdice_l10(v1) 构成机制单变量对照.
    轮数/warmup/快照策略恢复筛选协议; 机制(EMA)与 λ=0.10 不变."""
    def __init__(self, plans, configuration, fold, dataset_json, device=torch.device('cuda')):
        super().__init__(plans, configuration, fold, dataset_json, device)
        print(f"[WtdiceL10V2-300] parent = WtdiceL10V2 (机制单变量对照 vs v1 臂)")
        self.num_epochs = 300
        self.ours_warmup = 30
        self.dynw_warmup = 30
        self.snapshot_every = 10
        self.snapshot_start_epoch = 150
