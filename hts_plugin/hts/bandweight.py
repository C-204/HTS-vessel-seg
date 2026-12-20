# hts/bandweight.py — component W: dynamically weighted caliber-band terms.
#
# Band masks come from the attr channel (channel 1 of a 2-channel target);
# channel 0 (the segmentation label) alone reaches the inner loss, so the
# base CE/DC sees EXACTLY what it would see without this wrapper
# (bit-identical inputs, detach invariant).
#
# Band term: lambda · sum_b w_b · (1 - d_b), with a RECALL-STYLE band dice
#   d_b = 2s / (n + s),  s = sum(p_any · mask_b),  n = |mask_b|,
#   p_any = 1 - p_background  (gradients flow through p_any only).
# CONSTRUCT NOTE (registered): this form does not penalize over-segmentation
# inside a band — filling the whole band with probability scores full marks.
# Intentional: the band term is a targeted RECALL push; caliber fidelity is
# safeguarded by the base DC+CE, and the operating point is tuned by lambda.
#
# Dual-track split: torch.is_grad_enabled() sniffs the phase. Training-side
# band dice feed the DWA; validation-side accumulators are an OPTIONAL
# observation (val_tracking). Checkpoint selection is deliberately NOT part
# of this plugin — mixing tracks would pollute both signals.
import torch
from torch import nn

BANDS = ("thin", "med", "thick")


class BandWeightingLoss(nn.Module):
    """Wraps the inner loss (typically OmissionTargetingLoss wrapping the
    framework base loss). Expects a 2-channel target when band terms are on."""

    def __init__(self, inner, lam: float = 0.10,
                 T: float = 2.0, smooth: float = 1e-5,
                 dw_cap: float = 0.15, loss_floor: float = 0.05,
                 band_ids=None, val_tracking: bool = False,
                 hook_check_steps: int = 500):
        super().__init__()
        self.inner = inner
        self.lam = lam
        self.T = T
        self.smooth = smooth
        self.dw_cap = dw_cap
        self.loss_floor = loss_floor
        self.band_ids = band_ids or {"thin": 1, "med": 2, "thick": 3}
        self.val_tracking = val_tracking
        self.dynw_enabled = False          # epoch gate (warmup), host-driven
        self.w = {b: 1.0 for b in BANDS}   # current training weights
        # hook-connection watchdog state: the loss counts training forwards;
        # the host increments hook_calls at each epoch start. If dynamic=True
        # and the counter runs past hook_check_steps with zero calls, the
        # hooks were never connected — warn ONCE, loudly.
        self.train_forwards = 0
        self.hook_calls = 0
        self.hook_check_steps = hook_check_steps
        self._hook_warned = False
        self._reset_trackers()

    def _reset_trackers(self):
        self._dice_sum = {b: 0.0 for b in BANDS}
        self._dice_n = {b: 0 for b in BANDS}
        self._val_dice_sum = {b: 0.0 for b in BANDS}
        self._val_dice_n = {b: 0 for b in BANDS}

    def reset_epoch_stats(self):
        self._reset_trackers()

    def set_weights(self, w):
        self.w = {b: float(w[b]) for b in BANDS}

    def pop_epoch_means(self):
        """Per-band mean training dice (None for empty bands); resets counters.
        Call from on_epoch_end."""
        means = {b: (self._dice_sum[b] / self._dice_n[b] if self._dice_n[b] else None)
                 for b in BANDS}
        self._dice_sum = {b: 0.0 for b in BANDS}
        self._dice_n = {b: 0 for b in BANDS}
        return means

    def pop_val_means(self):
        """Per-band mean validation dice (None if empty or tracking off)."""
        if not self.val_tracking:
            return {b: None for b in BANDS}
        means = {b: (self._val_dice_sum[b] / self._val_dice_n[b]
                     if self._val_dice_n[b] else None) for b in BANDS}
        self._val_dice_sum = {b: 0.0 for b in BANDS}
        self._val_dice_n = {b: 0 for b in BANDS}
        return means

    @staticmethod
    def _split_target(target):
        """Channel split: inner loss sees channel 0 only; the attr channel
        stays here (shape (B,1,...) preserved)."""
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
        if torch.is_grad_enabled():
            self.train_forwards += 1
            if (self.train_forwards > self.hook_check_steps
                    and self.hook_calls == 0 and not self._hook_warned):
                self._hook_warned = True
                print("[hts] ===============================================\n"
                      "[hts] WARNING: dynamic band weighting is ON but no epoch"
                      " hook has fired after "
                      f"{self.train_forwards} training steps.\n"
                      "[hts] The band term is INACTIVE (weights frozen at 1:1:1,"
                      " no DWA). This is a SILENT downgrade of the method.\n"
                      "[hts] Fix: connect on_epoch_start/on_epoch_end to this"
                      " loss (see hts/hooks.py), or set dynamic=False"
                      " explicitly.\n"
                      "[hts] ===============================================")
            if not self.dynw_enabled:
                return total          # warmup: training forward short-circuits
        # Stage-0 seg tensor — two-level unpack: networks that return
        # (ds_list, union, cls) need [0] twice; pure DS nets are a list.
        out = net_output[0] if isinstance(net_output, (list, tuple)) else net_output
        out0 = out[0] if isinstance(out, (list, tuple)) else out
        with torch.no_grad():         # band masks are constants (detach invariant)
            masks = {b: (attr0 == self.band_ids[b]) for b in BANDS}
        prob = torch.softmax(out0, dim=1)
        p_any = 1.0 - prob[:, 0:1]    # carries grad (band-term gradient path)
        dices = {}
        for b in BANDS:
            m = masks[b]
            n = m.sum()
            if n > 0:
                s = (p_any * m).sum()
                d_b = (2.0 * s + self.smooth) / (n + s + self.smooth)
                dices[b] = d_b
                if torch.is_grad_enabled():   # gradient feedback: training side only
                    self._dice_sum[b] += float(d_b.detach())
                    self._dice_n[b] += 1
                elif self.val_tracking:       # validation side: optional observation
                    self._val_dice_sum[b] += float(d_b.detach())
                    self._val_dice_n[b] += 1
        if not self.dynw_enabled or not dices:
            return total
        band_term = 0.0
        for b, d_b in dices.items():
            band_term = band_term + self.w[b] * (1.0 - d_b)
        return total + self.lam * band_term
