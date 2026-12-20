# hts/omission.py — component O: skeleton-difference omission targeting.
#
# Mechanism (all weighting maps under no_grad — they decide WHERE to learn,
# never the gradient direction):
#   d_rec   = relu(S_gt · (1 - dilate(S_pred, r)))        missed skeleton pts
#   near    = dilate(p_vessel, bridge_radius)              close to a prediction
#   bridge  = d_rec · near        -> weight beta_bridge   broken bridges
#   far     = d_rec · (1 - near)  -> weight beta_far      far omissions (tips)
#   W       = dilate(beta_bridge·bridge + beta_far·far, d)   bounded map
#   loss   += lam · mean(W · CE)
#
# Empty-GT patches: skel_gt = 0 -> d_rec = 0 -> W = 0, no special-casing.
# The term only touches the highest-resolution head: with deep supervision
# enabled, net_output/target are lists and index [0] is used.
import torch
import torch.nn.functional as F
from torch import nn

from .skeleton import SoftSkel3D


class OmissionTargetingLoss(nn.Module):
    """Wraps ANY base loss (deep-supervision wrappers pass through untouched)
    and adds the bounded omission-targeting CE term on the stage-0 output."""

    def __init__(self, base, lam: float = 1.0, r: int = 3, d: int = 3,
                 beta_bridge: float = 4.0, beta_far: float = 1.0,
                 bridge_radius: int = 5, skel_iter: int = 20,
                 vessel_labels=(1, 2), ignore_index=None,
                 margin: float = 0.0, lam_margin: float = 0.0):
        super().__init__()
        self.base = base
        self.lam = lam
        self.r = r
        self.d = d
        self.beta_bridge = beta_bridge
        self.beta_far = beta_far
        self.bridge_radius = bridge_radius
        self.skel = SoftSkel3D(skel_iter)
        self.vessel_labels = tuple(vessel_labels)
        self.ignore_index = ignore_index
        # Skeleton margin term: push GT-skeleton probability up to >= margin.
        # Default OFF (0). CE saturates near the 0.5 decision line and 3D
        # thin-skeleton probabilities oscillate bead-like along the skeleton;
        # margin provides a sustained push. Enable only with a reason.
        self.margin = margin
        self.lam_margin = lam_margin
        self.enabled = False  # warmup gate, driven by the host trainer

    def _dilate(self, x, rad):
        # Isotropic dilation in VOXEL units. An anisotropy-corrected ellipsoid
        # kernel is a possible future refinement, not the current recipe.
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
        prob_all = torch.softmax(out0, dim=1)   # carries grad; no_grad uses are untracked
        with torch.no_grad():
            W = None
            skel_gts = []
            for lab in self.vessel_labels:      # per-class differencing, summed
                gt_c = (tgt0[:, 0:1] == lab).float()          # (B,1,D,H,W)
                pr_c = prob_all[:, lab:lab + 1]
                skel_gt = self.skel(gt_c)
                skel_gts.append(skel_gt)
                skel_pred = self.skel(pr_c)
                d_rec = torch.relu(skel_gt * (1.0 - self._dilate(skel_pred, self.r)))
                near = self._dilate(pr_c, self.bridge_radius)
                w_bridge = d_rec * near
                w_far = d_rec * (1.0 - near)
                Wc = (self.beta_bridge * self._dilate(w_bridge, self.d)
                      + self.beta_far * self._dilate(w_far, self.d))
                W = Wc if W is None else W + Wc
        ce_ignore = -100 if self.ignore_index is None else self.ignore_index
        ce_map = F.cross_entropy(out0, tgt0[:, 0].long(), reduction="none",
                                 ignore_index=ce_ignore)[:, None]
        ours_term = (W * ce_map).mean()
        total = base + self.lam * ours_term
        if self.lam_margin > 0 and self.margin > 0:
            margin_term = 0.0
            for i, lab in enumerate(self.vessel_labels):
                skel_c = skel_gts[i]            # constant mask (computed in no_grad)
                pc = prob_all[:, lab:lab + 1]
                margin_term = margin_term + (skel_c * F.relu(self.margin - pc)).mean()
            total = total + self.lam_margin * margin_term
        return total
