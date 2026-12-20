# hts/attr.py — caliber-band attribution maps for component W.
#
# compute_attr reproduces the paper recipe exactly:
#   GT foreground -> Lee 3D skeleton -> EDT in PHYSICAL mm (sampling=spacing)
#   -> skeleton-point radius r (mm) -> band id = digitize(r, [thin, med]) + 1
#   -> propagate band ids from skeleton points to the nearest foreground
#      voxel (EDT indices) -> footprint invariant: attr > 0 <=> fg > 0.
#
# Boundary convention (registered decision): digitize sends r >= med_mm to
# the thick band; the evaluation side uses r > med_mm. The two agree except
# exactly at r == med_mm (~5.9% of skeleton points when z-spacing is 1.5 mm,
# because 2*1.5 is binary-exact). This is a project-wide single convention —
# keep it consistent between training and evaluation, document it once.
#
# RED LINE: spacing must be physical mm in the SAME axis order as the array.
# Never hard-code a dataset-specific target spacing. If spacing is missing,
# the provider falls back to isotropic (1,1,1) with a loud WARNING.
import hashlib
import os
import tempfile

import numpy as np
from scipy import ndimage


def _skel3d(mask):
    from skimage.morphology import skeletonize
    m = mask.astype(bool)
    try:
        return skeletonize(m, method="lee")
    except TypeError:
        from skimage.morphology import skeletonize_3d
        return skeletonize_3d(m)


def compute_attr(gt_labels, spacing, thin_mm: float, med_mm: float):
    """gt_labels: 3D int labels {0, 1, 2, ...}; axis order = spacing order.
    Returns (attr uint8, n_skeleton_points) or (None, 0) for empty/skeleton-
    less foreground."""
    fg = gt_labels > 0
    if not fg.any():
        return None, 0
    skel = _skel3d(fg)
    if not skel.any():
        return None, 0
    edt = ndimage.distance_transform_edt(fg, sampling=tuple(spacing))
    r = edt[skel]                                     # skeleton radius in mm
    cls = (np.digitize(r, [thin_mm, med_mm]) + 1).astype(np.uint8)   # 1/2/3
    _, idx = ndimage.distance_transform_edt(~skel, sampling=tuple(spacing),
                                            return_indices=True)
    attr = np.zeros(fg.shape, np.uint8)
    attr[skel] = cls
    attr = attr[tuple(idx)].astype(np.uint8)
    attr[~fg] = 0                                     # footprint invariant
    return attr, int(skel.sum())


class AttrProvider:
    """Three attr sourcing modes (config-free usage: mode='lazy-cache').

    lazy-cache   (default, recommended) Compute on first encounter from the
                 full-volume GT, cache to disk, reuse afterwards. Full-volume
                 computation is MANDATORY: patch-wise skeletons are truncated.
    precomputed  User registers ready-made attr volumes (e.g. produced by an
                 offline injection script).
    per-patch    Compute on the given patch. NOT recommended: patch skeletons
                 are truncated, which corrupts band statistics near borders.
    """
    _warned = {}

    def __init__(self, mode: str = "lazy-cache", cache_dir=None,
                 band_mm=(1.5, 3.0)):
        if mode not in ("lazy-cache", "precomputed", "per-patch"):
            raise ValueError(f"unknown attr mode: {mode}")
        self.mode = mode
        self.band_mm = tuple(float(x) for x in band_mm)
        self.cache_dir = cache_dir or os.path.join(
            os.path.expanduser("~"), ".cache", "hts", "attr")
        if self.mode == "lazy-cache":
            os.makedirs(self.cache_dir, exist_ok=True)
        self._precomputed = {}

    @property
    def thin_mm(self):
        return self.band_mm[0]

    @property
    def med_mm(self):
        return self.band_mm[1]

    def register(self, case_id: str, attr: np.ndarray):
        if self.mode != "precomputed":
            raise RuntimeError("register() is only valid in precomputed mode")
        self._precomputed[case_id] = attr

    @staticmethod
    def _warn(key, msg):
        if not AttrProvider._warned.get(key, False):
            AttrProvider._warned[key] = True
            print(f"[hts] WARNING: {msg}")

    def _cache_path(self, case_id, gt_labels, spacing):
        gt_hash = hashlib.md5(np.ascontiguousarray(gt_labels).tobytes()) \
            .hexdigest()[:8]
        sp_hash = hashlib.md5(
            repr(tuple(float(x) for x in spacing)).encode()).hexdigest()[:8]
        return os.path.join(
            self.cache_dir,
            f"{case_id}_{gt_hash}_{self.thin_mm}_{self.med_mm}_{sp_hash}.npy")

    def get_attr(self, case_id: str, gt_labels, spacing):
        """Return the uint8 attr map for one case (full volume), or None for
        empty foreground. spacing: physical mm, same axis order as the array."""
        if spacing is None:
            spacing = (1.0, 1.0, 1.0)
            self._warn("spacing", "spacing missing — fell back to isotropic "
                       "(1,1,1) mm. Band boundaries are now VOXEL-based; "
                       "this breaks the physical-mm caliber semantics. "
                       "Provide real spacing.")
        if self.mode == "precomputed":
            if case_id not in self._precomputed:
                raise KeyError(f"no precomputed attr for case {case_id}")
            return self._precomputed[case_id]
        if self.mode == "per-patch":
            self._warn("per-patch", "per-patch attr truncates skeletons at "
                       "patch borders; lazy-cache is the recommended mode.")
            attr, _ = compute_attr(gt_labels, spacing, self.thin_mm, self.med_mm)
            return attr
        # lazy-cache
        cpath = self._cache_path(case_id, gt_labels, spacing)
        if os.path.exists(cpath):
            return np.load(cpath)
        attr, _ = compute_attr(gt_labels, spacing, self.thin_mm, self.med_mm)
        if attr is None:
            return None
        fd, tmp = tempfile.mkstemp(suffix=".npy", dir=self.cache_dir)
        os.close(fd)
        try:
            np.save(tmp, attr)                # tmp already ends with .npy
            os.replace(tmp, cpath)            # atomic publish
        finally:
            if os.path.exists(tmp):
                os.remove(tmp)
        return attr

    def qc_report(self, attr):
        """Band-proportion self check. Reference domain (liver CT): thin ~1.2%,
        med ~33.6%, thick ~65.2% of the FOREGROUND. Wild deviations after a
        project transfer mean band_mm must be re-tuned."""
        fg = attr > 0
        n = int(fg.sum())
        if n == 0:
            return {"foreground": 0}
        prop = {b: float((attr == i).sum()) / n
                for b, i in (("thin", 1), ("med", 2), ("thick", 3))}
        prop["foreground"] = n
        if prop["thin"] < 1e-4:
            self._warn("empty-thin", "thin band is (near-)empty; check band_mm "
                       "against this domain's caliber distribution.")
        if prop["thin"] > 0.10:
            self._warn("fat-thin", f"thin band = {prop['thin']:.1%} of the "
                       "foreground (>10%); band_mm likely mis-calibrated for "
                       "this domain.")
        return prop
