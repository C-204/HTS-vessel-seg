# HTS — Hierarchical Topology Supervision
#
# A plug-and-play, training-only supervision framework for 3D vessel
# segmentation. Three components, all confined to the training objective:
#   W — dynamic band weighting      (caliber-stratified budget allocation)
#   O — omission targeting          (skeleton-difference miss localization
#                                    with bridge/endpoint triage)
#   A — dual auxiliary heads        (vascularity/class representation
#                                    decoupling; optional extension)
#
# Design contract (do not break):
#   * All gradient flow comes from the training side; every weighting map is
#     computed under torch.no_grad() (weights decide WHERE to learn, never the
#     gradient direction).
#   * Network architecture and inference are untouched.
#   * Band weights are per-epoch and bounded (rate-capped, change-capped).
#
# torch-dependent exports are lazy (PEP 562): the attr subpackage works in
# torch-free data-preparation environments (numpy/scipy/skimage only).
import importlib

__version__ = "0.1.0"

_TORCH_EXPORTS = {
    "SoftSkel3D": "hts.skeleton",
    "OmissionTargetingLoss": "hts.omission",
    "BandWeightingLoss": "hts.bandweight",
    "DWAController": "hts.dwa",
}
_NUMPY_EXPORTS = {
    "HTSConfig": "hts.config",
    "AttrProvider": "hts.attr",
    "compute_attr": "hts.attr",
}

def __getattr__(name):
    mod_name = _NUMPY_EXPORTS.get(name) or _TORCH_EXPORTS.get(name)
    if mod_name is None:
        raise AttributeError(f"module 'hts' has no attribute {name!r}")
    try:
        return getattr(importlib.import_module(mod_name), name)
    except ImportError as e:  # pragma: no cover
        raise ImportError(
            f"'{name}' requires torch; install torch or use the numpy-only "
            f"exports (HTSConfig / AttrProvider / compute_attr).") from e

def __dir__():
    return sorted(set(globals()) | set(_NUMPY_EXPORTS) | set(_TORCH_EXPORTS))

__all__ = ["__version__"] + sorted(set(_NUMPY_EXPORTS) | set(_TORCH_EXPORTS))
