# hts/adapters.py — framework adapters for component A (dual auxiliary heads).
#
# An adapter does exactly three things: locate the deepest decoder feature
# module, probe its channel count (via a dummy forward), and hand the pair to
# DualAuxiliaryHeads. Everything else (heads, losses) is shared.
#
# Status (honest):
#   nnunet_plainconv   production-verified (paper main results)
#   monai_unet         SOP verified (paper cross-backbone arms)
#   monai_transformer  verified on SwinUNETR (full-res decoder1) and SegMamba
#                      (wrapper: net.net.decoder1, half-res + shim)
#   generic_hook       escape hatch: any module whose forward output is the
#                      deepest decoder feature tensor
from .heads import DualAuxiliaryHeads


def _probe_device(net):
    """Probe input must follow the net's device (some backbones are CUDA-only
    in forward)."""
    try:
        return next(net.parameters()).device
    except StopIteration:
        return None


def make_heads(net, adapter: str, probe_input=None, in_channels=None,
               feature_module=None):
    """Attach DAH heads to `net` with the chosen adapter. Returns the wrapped
    network (DualAuxiliaryHeads). Raise on unknown adapter."""
    if adapter == "nnunet_plainconv":
        # PlainConvUNet: decoder.stages[-1] outputs full-resolution features.
        if not hasattr(net, "decoder") or not hasattr(net.decoder, "stages"):
            raise RuntimeError("nnunet_plainconv adapter needs net.decoder.stages")
        return DualAuxiliaryHeads(net, net.decoder.stages[-1],
                                  probe_input=probe_input,
                                  in_channels=in_channels)
    if adapter == "monai_unet":
        # MONAI UNet: net.model = Sequential([0] encoder [1] decoder [2] out);
        # net.model[1] outputs HALF resolution -> heads interpolate (shim).
        return DualAuxiliaryHeads(net, net.model[1],
                                  probe_input=probe_input,
                                  in_channels=in_channels)
    if adapter == "monai_transformer":
        # Route as in the paper's MONAI harness (verbatim): bare SwinUNETR has
        # decoder1 (full-res); SegMamba wrappers hide it at net.net.decoder1.
        if hasattr(net, "decoder1") and hasattr(net, "out"):
            feat_mod = net.decoder1
        elif hasattr(net, "net") and hasattr(net.net, "decoder1"):
            feat_mod = net.net.decoder1
        else:
            raise RuntimeError("monai_transformer adapter: no decoder1 found "
                               "(SwinUNETR bare or SegMamba wrapper expected)")
        return DualAuxiliaryHeads(net, feat_mod,
                                  probe_input=probe_input,
                                  in_channels=in_channels)
    if adapter == "generic_hook":
        # Escape hatch: caller supplies the feature module directly.
        if feature_module is None:
            raise ValueError("generic_hook requires feature_module=<module "
                             "whose forward output is the deepest decoder "
                             "feature tensor>")
        return DualAuxiliaryHeads(net, feature_module,
                                  probe_input=probe_input,
                                  in_channels=in_channels)
    if adapter == "none":
        return net
    raise ValueError(f"unknown adapter: {adapter}; "
                     f"known: nnunet_plainconv, monai_unet, monai_transformer, "
                     f"generic_hook, none")


def monai_auto(net):
    """The paper's MONAI harness auto-routing (verbatim semantics): pick the
    decoder-end module for bare SwinUNETR / SegMamba wrapper / MONAI UNet."""
    if hasattr(net, "decoder1") and hasattr(net, "out"):
        return net.decoder1
    if hasattr(net, "net") and hasattr(net.net, "decoder1"):
        return net.net.decoder1
    return net.model[1]
