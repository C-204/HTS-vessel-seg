# hts/dwa.py — dynamic weight allocator (DWA), v2-EMA mechanism (paper recipe).
#
# Rate-based weights (DWA principle, Liu et al., CVPR 2019) with two anti-
# shock guards:
#   1. rate-denominator floor: late in training the band losses shrink to a
#      1e-3 noise plateau; raw ratios then respond to noise and the weights
#      wander. The floor keeps the ratio meaningful.
#   2. per-epoch change cap: single-epoch noise spikes become slow drifts.
# v2 mechanism: the rate uses an EMA (alpha=0.3) of the band LOSS, which
# filters noise and adapts to each band's noise level automatically (no hand-
# tuned dead zones). History < 2 EMA epochs -> weights do not move.
import math

BANDS = ("thin", "med", "thick")


class DWAController:
    """Stateful controller: feed per-band mean dice each epoch, receive the
    next-epoch weights (or None while history is insufficient)."""

    def __init__(self, T: float = 2.0, dw_cap: float = 0.15,
                 loss_floor: float = 0.05, ema_alpha: float = 0.3,
                 rate_cap: float = 3.0):
        self.T = T
        self.dw_cap = dw_cap
        self.loss_floor = loss_floor
        self.ema_alpha = ema_alpha
        self.rate_cap = rate_cap
        self._ema = {b: None for b in BANDS}
        self._ema_prev = {b: None for b in BANDS}

    def reset(self):
        self._ema = {b: None for b in BANDS}
        self._ema_prev = {b: None for b in BANDS}

    def update(self, means, current_weights):
        """means: {band: mean dice | None} from the TRAINING track only.
        current_weights: {band: w} applied this epoch.
        Returns {band: w_next} or None (history < 2 EMA epochs)."""
        for b in BANDS:
            if means.get(b) is not None:
                L = 1.0 - means[b]
                self._ema_prev[b] = self._ema[b]
                self._ema[b] = L if self._ema[b] is None else \
                    self.ema_alpha * L + (1 - self.ema_alpha) * self._ema[b]
        if any(self._ema_prev[b] is None for b in BANDS):
            return None                              # EMA history < 2 epochs
        r = {b: min(self._ema[b] / max(self._ema_prev[b], self.loss_floor),
                    self.rate_cap) for b in BANDS}
        w_t = {b: math.exp(r[b] / self.T) for b in BANDS}
        mean_w = sum(w_t.values()) / 3.0
        w_t = {b: w_t[b] / mean_w for b in BANDS}    # budget ~ constant
        w_new = {b: current_weights[b] + max(-self.dw_cap,
                                             min(self.dw_cap,
                                                 w_t[b] - current_weights[b]))
                 for b in BANDS}
        return w_new
