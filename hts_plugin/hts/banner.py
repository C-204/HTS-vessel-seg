# hts/banner.py — method-completeness banner (one print, first minute).
#
# The complete paper method = O + W(dynamic) + A. Anything less must be
# visible to the user immediately, not discovered after a failed experiment.
# This merges the two warnings (S absent, dynamic state) into one banner.
COMPATIBLE_ADAPTERS = ("nnunet_plainconv", "monai_unet",
                       "monai_transformer", "generic_hook")


def print_completeness_banner(loss, heads_attached: bool, adapter: str = None,
                              dynamic: bool = True):
    """Call once at training start. `loss` is the outer BandWeightingLoss;
    `heads_attached` tells whether the DAH heads are mounted; `dynamic` is
    the configured intent (dynamic=True = full recipe)."""
    if heads_attached:
        s_line = "A  ✓ attached"
    else:
        s_line = ("A  ✗ NOT attached — running O+W only, NOT the complete "
                  "paper method (A adds +3.2pp in the paper's ablation)")
    print("[hts] ==================================================  method completeness")
    print(f"[hts]  O (omission targeting)   ✓ active after warmup")
    w_state = "dynamic DWA (full recipe)" if dynamic else \
        "STATIC frozen weights (compatibility mode — retention UNMEASURED)"
    print(f"[hts]  W (band weighting)        ✓ mounted, {w_state}")
    print(f"[hts]  {s_line}")
    if adapter:
        print(f"[hts]  adapter: {adapter}")
    if not heads_attached:
        print(f"[hts]  compatible A adapters: {', '.join(COMPATIBLE_ADAPTERS)}")
        print("[hts]  attach example:  net = DualAuxiliaryHeads(net, feature_module=<deepest decoder stage>, probe_input=x)")
        print("[hts]  if your backbone differs: wrap a hook that returns the deepest decoder"
              " feature tensor (generic_hook contract), or continue knowingly with O+W.")
    print("[hts] ==================================================  method completeness")
