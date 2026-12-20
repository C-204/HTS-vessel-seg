# hts/config.py — the parameter ledger. Every field is a decision, not a default.
#
# Red lines (enforced elsewhere, documented here):
#   * spacing is REQUIRED per case for attr computation (physical-mm EDT).
#     Missing spacing degrades to isotropic (1,1,1) with a loud WARNING —
#     never hard-code a dataset-specific target spacing.
#   * band_mm is a DOMAIN parameter: (1.5, 3.0) was calibrated on liver CT
#     via a difficulty-spectrum sweep. Re-tune per project and run the
#     band-proportion QC (see AttrProvider.qc_report) after re-tuning.
#   * num_iter for the skeleton operator must be >= the largest vessel radius
#     in voxels, otherwise thick vessels lose their ridge line and the
#     omission corridor degenerates. Default 20 (history: 40 -> 20).
from dataclasses import dataclass, field
from typing import Optional, Tuple


@dataclass
class HTSConfig:
    # ---- W: dynamic band weighting --------------------------------------
    # Paper main recipe: lambda_band = 0.10 (knee of the dose curve).
    lam_band: float = 0.10
    # Caliber band edges (mm, vessel radius = EDT at skeleton points).
    # Band assignment: thin < band_mm[0], med in [band_mm[0], band_mm[1]),
    # thick >= band_mm[1] (digitize semantics, matches the evaluation side).
    band_mm: Tuple[float, float] = (1.5, 3.0)
    # DWA (dynamic weight allocator) hyper-parameters. These are ADVANCED
    # options: validated on liver CT only, treat as research-grade elsewhere.
    dwa_T: float = 2.0            # temperature of the rate-based weights
    dwa_dw_cap: float = 0.15      # per-epoch weight change cap (anti-shock 1)
    dwa_loss_floor: float = 0.05  # rate-denominator floor (anti-shock 2)
    dwa_ema_alpha: float = 0.3    # band-loss EMA (v2 mechanism, noise filter)
    # Static weights used when dynamic=False. Uniform 1:1:1 = "DWA frozen at
    # its initial state". 3:2:1 is a CHECKPOINT-SELECTION precedent, NOT a
    # loss-weight recipe — any non-uniform choice must be labelled as such.
    static_weights: Tuple[float, float, float] = (1.0, 1.0, 1.0)
    # dynamic=True is the DEFAULT: the default path is the full paper recipe.
    # Downgrades must be explicit (dynamic=False) or visible (missing-hook
    # warning); silent degradation is forbidden by design.
    dynamic: bool = True

    # ---- O: omission targeting ------------------------------------------
    lam_omission: float = 1.0
    omission_r: int = 3           # corridor radius: predicted-skeleton dilation
    omission_d: int = 3           # triage-map dilation
    beta_bridge: float = 4.0      # bridge-end weight bound (near prediction)
    beta_far: float = 1.0         # far-end weight bound (away from prediction)
    bridge_radius: int = 5        # "near prediction" dilation radius
    skel_iter: int = 20           # soft-skeleton iterations (>= max radius!)
    # Per-class skeleton differencing; single vessel-class data: (1,).
    vessel_labels: Tuple[int, ...] = (1, 2)

    # ---- A: dual auxiliary heads (optional extension) -------------------
    lam_union: float = 0.5
    lam_cls: float = 0.5

    # ---- shared ----------------------------------------------------------
    # Warmup epochs for both the omission term and the band term. The paper
    # protocol uses ~10% of total epochs (100 for 1000-epoch training).
    warmup: int = 100
    # CE ignore index forwarded to the omission CE map (None = unused).
    ignore_index: Optional[int] = None
    # Track validation-side band dice as an OPTIONAL observation. Checkpoint
    # selection is deliberately NOT part of this plugin (hand it back to the
    # host framework); when False the validation accumulators stay dark.
    val_tracking: bool = False

    def band_ids(self) -> dict:
        """Attribution-map values per band (0 = background)."""
        return {"thin": 1, "med": 2, "thick": 3}
