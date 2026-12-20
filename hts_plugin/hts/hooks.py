# hts/hooks.py — the epoch contract that drives warmup gating and DWA.
#
# Two calls per epoch, both REQUIRED when dynamic=True:
#   on_epoch_start(epoch): warmup gates + reset accumulators
#   on_epoch_end(epoch):   pop training-track means -> DWA -> next weights
#
# Wiring examples (any framework with an epoch loop):
#   raw loop:        hts.on_epoch_start(ep) / hts.on_epoch_end(ep)  (2 lines)
#   MONAI Engine:    ENGINE.add_event_handler(Events.EPOCH_STARTED, ...)
#   Lightning:       def on_train_epoch_start(self): hts.on_epoch_start(...)
#   nnU-Net v2:      override on_epoch_start / on_epoch_end in the trainer
#
# If neither call ever fires while dynamic=True, the band term stays inactive
# (weights frozen at 1:1:1, no DWA) — a SILENT downgrade. The loss-side
# forward counter detects this and warns loudly once (see BandWeightingLoss).
from .bandweight import BANDS
from .omission import OmissionTargetingLoss


class HTSEpochHooks:
    """Mixin for a host trainer/object holding: .loss (BandWeightingLoss),
    .inner_omission (OmissionTargetingLoss), .config (HTSConfig),
    .dwa (DWAController), .current_epoch, .num_epochs."""

    def _find_omission(self):
        om = getattr(self, "inner_omission", None)
        if isinstance(om, OmissionTargetingLoss):
            return om
        cur = getattr(self, "loss", None)
        seen = set()
        while cur is not None and id(cur) not in seen:
            if isinstance(cur, OmissionTargetingLoss):
                return cur
            seen.add(id(cur))
            cur = getattr(cur, "inner", None)
        return None

    def _hts_gates(self, epoch: int):
        self.loss.hook_calls += 1
        om = self._find_omission()
        if om is not None:
            om.enabled = epoch >= self.config.warmup          # O warmup
        else:
            print("[hts] WARNING: OmissionTargetingLoss not found in the loss chain; "
                  "OT warmup gate not set")
        self.loss.dynw_enabled = epoch >= self.config.warmup   # W warmup
        self.loss.reset_epoch_stats()

    def hts_on_epoch_start(self, epoch: int):
        self._hts_gates(epoch)

    def hts_on_epoch_end(self, epoch: int):
        if self.config.dynamic:
            means = self.loss.pop_epoch_means()
            w_new = self.dwa.update(means, self.loss.w)
            if w_new is not None:
                self.loss.set_weights(w_new)
        self.loss.pop_val_means()   # clears optional validation accumulators

    def hts_check_health(self):
        """Call once after ~1 epoch of training (optional but recommended):
        verifies the hooks actually fired and reports the component status."""
        om = self._find_omission()
        o_state = 'ON' if (om is not None and om.enabled) else 'warmup'
        status = (f"O={o_state} "
                  f"W={'dynamic' if self.loss.dynw_enabled else 'inactive'} "
                  f"hooks={self.loss.hook_calls} calls")
        if self.config.dynamic and self.loss.hook_calls == 0:
            status += "  !! hooks NOT connected — see the WARNING printed by the loss"
        print(f"[hts] {status}")
        return self.loss.hook_calls > 0


def wire_static_weights(loss, static_weights):
    """dynamic=False path: freeze uniform (or user-specified) weights.
    COMPATIBILITY MODE — no warmup gating, no DWA. The static-mode retention
    of the paper's gains is UNMEASURED; this mode carries a compatibility
    promise only, never a performance claim."""
    w = {"thin": float(static_weights[0]),
         "med": float(static_weights[1]),
         "thick": float(static_weights[2])}
    loss.set_weights(w)
    loss.dynw_enabled = True     # band term active with frozen weights
    return w
