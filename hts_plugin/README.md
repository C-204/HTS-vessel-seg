# HTS — Hierarchical Topology Supervision

Plug-and-play, **training-only** supervision for 3D vessel segmentation
(hepatic/portal veins, coronaries, retinal vessels, ...). Three components:

| Tag | Component | What it does |
|-----|-----------|--------------|
| **DBW** | dynamic band weighting | allocates the supervision budget across caliber bands (thin/med/thick), weights adapted per epoch by a rate-based controller |
| **OT** | omission targeting | skeleton-difference maps locate missed vessels during training; band budget is delivered to missed segments with bridge/endpoint triage (bounded weights) |
| **DAH** | dual auxiliary heads | union + HV/PV classification heads on the deepest decoder feature decouple vascularity from class representation (inference untouched) |

Full paper recipe: **O + W(dynamic) + A**, lambda_band = 0.10, warmup ≈ 10%
of total epochs. Network architecture and inference are never modified.

## Install

```bash
pip install -e .            # training use: needs torch
# attr-only (data preparation, no torch): numpy + scipy + scikit-image suffice
```

## Quickstart (raw PyTorch loop)

```python
import torch
from hts import HTSConfig, BandWeightingLoss, DWAController
from hts.omission import OmissionTargetingLoss
from hts.heads import DualAuxiliaryHeads, AuxiliaryLoss
from hts.hooks import HTSEpochHooks
from hts.banner import print_completeness_banner
from hts.adapters import make_heads

cfg = HTSConfig()                                  # paper defaults

# 1. heads (component A) — pick the adapter for your backbone
net = make_heads(net, "nnunet_plainconv", probe_input=torch.zeros(1, c_in, *patch))

# 2. loss chain:  DBW -> aux -> OT -> your base loss
base = YourDiceCELoss()                            # deep-supervision wrappers pass through
ot   = OmissionTargetingLoss(base, lam=cfg.lam_omission, r=cfg.omission_r,
                             d=cfg.omission_d, beta_bridge=cfg.beta_bridge,
                             beta_far=cfg.beta_far, bridge_radius=cfg.bridge_radius,
                             skel_iter=cfg.skel_iter, vessel_labels=cfg.vessel_labels)
aux  = AuxiliaryLoss(ot, lam_union=cfg.lam_union, lam_cls=cfg.lam_cls)
loss = BandWeightingLoss(aux, lam=cfg.lam_band, T=cfg.dwa_T,
                         dw_cap=cfg.dwa_dw_cap, loss_floor=cfg.dwa_loss_floor,
                         val_tracking=cfg.val_tracking)

dwa = DWAController(T=cfg.dwa_T, dw_cap=cfg.dwa_dw_cap,
                    loss_floor=cfg.dwa_loss_floor, ema_alpha=cfg.dwa_ema_alpha)


class Host(HTSEpochHooks):
    pass

host = Host()
host.loss = loss
host.config = cfg
host.dwa = dwa
host.inner_omission = ot

# 3. two calls per epoch (the ONLY wiring the framework needs)
for epoch in range(epochs):
    host.hts_on_epoch_start(epoch)                 # warmup gates + reset
    for x, y in train_loader:                      # y = 2-channel (seg, attr)
        loss_value = loss(net(x), y)
        ...
    host.hts_on_epoch_end(epoch)                   # DWA update
print_completeness_banner(loss, heads_attached=True)
```

The target's second channel is the **caliber-band attribution map**
(compute once per case, cached):

```python
from hts import AttrProvider
prov = AttrProvider(band_mm=cfg.band_mm)           # lazy-cache, default
attr = prov.get_attr(case_id, gt_labels, spacing)  # spacing = physical mm!
target = torch.stack([seg, attr], dim=1)           # (B, 2, D, H, W)
prov.qc_report(attr)                               # band-proportion self check
```

## Semantics matrix (dynamic x hooks)

| hooks connected | dynamic=True | dynamic=False |
|---|---|---|
| **yes** | full paper recipe (warmup + DWA) | intermediate: warmup gate on, weights frozen |
| **no** | loud WARNING, band term inactive | floor: no warmup, uniform weights from step 0 |

dynamic=True is the default: the default path is the full method. Downgrades
must be explicit (`dynamic=False`) or visible (the warning). The
intermediate and floor modes are COMPATIBILITY modes: the static-mode
retention of the paper's gains is **unmeasured** — they carry a
compatibility promise only, never a performance claim.

## Honest boundaries

* **Checkpoint selection is not part of the plugin.** Validation-side band
  dice can be observed (`val_tracking=True`) but the paper's selection layer
  stays with the host framework. Mixing tracks pollutes both signals.
* **band_mm is a domain parameter.** (1.5, 3.0) was calibrated on liver CT
  via a difficulty-spectrum sweep. Re-tune per project; run
  `AttrProvider.qc_report` afterwards (reference domain: thin ≈ 1.2%,
  med ≈ 33.6%, thick ≈ 65.2% of the foreground).
* **spacing is a red line.** Physical mm, same axis order as the array;
  missing spacing degrades to isotropic with a loud warning — never
  hard-code a dataset-specific spacing.
* **`skel_iter` must be >= the largest vessel radius in voxels**, otherwise
  thick vessels lose their ridge and the omission corridor degenerates.
* **DWA hyper-parameters are advanced options** validated on liver CT only.
* Band-term dice is recall-style by design (zero penalty for
  over-segmentation inside a band); caliber fidelity is safeguarded by the
  base Dice+CE term.

## Framework wiring

| Framework | on_epoch_start | on_epoch_end |
|---|---|---|
| raw loop | 1 line | 1 line |
| MONAI Engine | `Events.EPOCH_STARTED` handler | `Events.EPOCH_COMPLETED` handler |
| PyTorch Lightning | `on_train_epoch_start` | `on_train_epoch_end` |
| nnU-Net v2 | override `on_epoch_start` | override `on_epoch_end` |

Adapters for component A: `nnunet_plainconv` (production-verified),
`monai_unet`, `monai_transformer` (SwinUNETR / SegMamba), `generic_hook`
(escape hatch), `none` (pure O+W).
