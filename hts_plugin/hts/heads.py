# hts/heads.py — component A: dual auxiliary heads (optional extension).
#
# Two lightweight heads on the DEEPEST decoder feature (VSNet/AVDNet-style
# representation injection; inference uses the main head only):
#   union_head : foreground vs background (Dice + BCE)
#   cls_head   : HV vs PV classification, CE computed INSIDE the GT
#                foreground only
#
# Training-time only: forward returns (main_out, union_logits, cls_logits)
# when training and the plain main_out otherwise — inference is untouched.
# The adapter (see adapters.py) supplies the feature module; this class is
# framework-agnostic.
import torch
import torch.nn.functional as F
from torch import nn


class DualAuxiliaryHeads(nn.Module):
    """Wraps a backbone network. `feature_module` is the module whose forward
    output is the deepest decoder feature (found by the framework adapter);
    `probe_input` is a dummy input used once at construction to detect the
    feature channel count (pass `in_channels` to skip probing)."""

    def __init__(self, net, feature_module, probe_input=None, in_channels=None,
                 hidden: int = 8):
        super().__init__()
        self.net = net
        self._feat = None
        self.union_head = None
        self.cls_head = None
        self._hook = feature_module.register_forward_hook(self._hook_fn)
        if in_channels is None:
            if probe_input is None:
                raise ValueError("provide probe_input or in_channels")
            with torch.no_grad():           # construction-time probe
                was_training = net.training
                net.eval()
                self.net(probe_input)
                net.train(was_training)
            if self._feat is None:
                raise RuntimeError("feature hook did not fire during probing; "
                                   "check the adapter's feature_module")
            in_channels = self._feat.shape[1]
        # Match the backbone's device/dtype: a host may pass an already-GPU
        # net, and newly constructed heads would otherwise stay on CPU.
        try:
            _p = next(self.net.parameters())
            _dev, _dtype = _p.device, _p.dtype
        except StopIteration:
            if torch.is_tensor(probe_input):
                _dev = probe_input.device
                _dtype = (probe_input.dtype if probe_input.is_floating_point()
                          else torch.float32)
            else:
                _dev, _dtype = torch.device("cpu"), torch.float32
        head_kw = dict(device=_dev, dtype=_dtype)
        self.union_head = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1, **head_kw),
            nn.InstanceNorm3d(hidden, affine=True, **head_kw),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(hidden, 1, kernel_size=1, **head_kw))      # logits; sigmoid in loss
        self.cls_head = nn.Sequential(
            nn.Conv3d(in_channels, hidden, kernel_size=3, padding=1, **head_kw),
            nn.InstanceNorm3d(hidden, affine=True, **head_kw),
            nn.LeakyReLU(inplace=True),
            nn.Conv3d(hidden, 2, kernel_size=1, **head_kw))      # 2 channels: HV / PV

    def _hook_fn(self, module, inp, out):
        self._feat = out[0] if isinstance(out, (tuple, list)) else out

    def __getattr__(self, name):
        # Attribute passthrough: hosts often access net.<attr> through the
        # wrapper (e.g. deep-supervision toggles). nn.Module resolution first,
        # then proxy to the inner network.
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.net, name)

    def forward(self, x):
        out = self.net(x)
        if self.training and self.union_head is not None and self._feat is not None:
            # Heads consume the decoder feature. If it is sub-resolution
            # (e.g. MONAI UNet's decoder outputs half resolution), interpolate
            # back to input resolution; full-resolution features (nnU-Net
            # PlainConv, SwinUNETR decoder1) skip the copy entirely.
            feat = (self._feat if self._feat.shape[-3:] == tuple(x.shape[2:])
                    else F.interpolate(self._feat, size=x.shape[2:],
                                       mode="trilinear", align_corners=False))
            return out, self.union_head(feat), self.cls_head(feat)
        return out                                  # eval: main output only


class AuxiliaryLoss(nn.Module):
    """Adds the two auxiliary losses to any inner loss. Expects the training
    forward of DualAuxiliaryHeads: net_output = (main_out, union_logits,
    cls_logits); any other structure passes through unchanged (eval mode)."""

    def __init__(self, inner, lam_union: float = 0.5, lam_cls: float = 0.5,
                 vessel_labels=(1, 2), smooth: float = 1e-5):
        super().__init__()
        self.inner = inner
        self.lam_union = lam_union
        self.lam_cls = lam_cls
        self.vessel_labels = tuple(vessel_labels)  # [1] = PV class
        self.smooth = smooth

    def forward(self, net_output, target):
        if isinstance(net_output, tuple) and len(net_output) == 3:
            seg_out, u_logits, c_logits = net_output
        else:
            seg_out, u_logits, c_logits = net_output, None, None
        total = self.inner(seg_out, target)
        if u_logits is None:
            return total
        tgt0 = target[0] if isinstance(target, (list, tuple)) else target
        with torch.no_grad():
            gt_u = (tgt0[:, 0:1] > 0).float()      # union foreground
        # -- union head: Dice + BCE --
        u_prob = torch.sigmoid(u_logits)
        dice_u = 1 - (2 * (u_prob * gt_u).sum() + self.smooth) / \
                     ((u_prob + gt_u).sum() + self.smooth)
        bce_u = F.binary_cross_entropy_with_logits(u_logits, gt_u)
        # -- classification head: HV=0 / PV=1, CE inside GT foreground only --
        cls_idx = (tgt0[:, 0:1] == self.vessel_labels[1]).long()
        ce_map = F.cross_entropy(c_logits, cls_idx[:, 0], reduction="none")[:, None]
        n_fg = gt_u.sum().clamp(min=1.0)
        ce_cls = (ce_map * gt_u).sum() / n_fg
        return total + self.lam_union * (dice_u + bce_u) + self.lam_cls * ce_cls
