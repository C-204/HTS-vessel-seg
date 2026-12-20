# hts/skeleton.py — soft 3D skeletonization (clDice-style).
#
# The erosion uses AXIS-SEPARATED kernels (3,1,1)/(1,3,1)/(1,1,3) instead of
# the official cubic k=5 kernel: under anisotropic voxels, thin vessels are
# often 1-2 voxels thick along z and a cubic k=5 erosion erases whole
# segments. This is a deliberate deviation from the clDice reference
# implementation; do not "fix" it back.
import torch
import torch.nn.functional as F
from torch import nn


class SoftSkel3D(nn.Module):
    """Differentiable soft skeleton for (B, 1, D, H, W) probability masks."""

    def __init__(self, num_iter: int = 20):
        super().__init__()
        self.num_iter = num_iter

    def soft_erode(self, img):
        p1 = -F.max_pool3d(-img, (3, 1, 1), (1, 1, 1), (1, 0, 0))
        p2 = -F.max_pool3d(-img, (1, 3, 1), (1, 1, 1), (0, 1, 0))
        p3 = -F.max_pool3d(-img, (1, 1, 3), (1, 1, 1), (0, 0, 1))
        return torch.min(torch.min(p1, p2), p3)

    def soft_dilate(self, img):
        return F.max_pool3d(img, (3, 3, 3), (1, 1, 1), (1, 1, 1))

    def soft_open(self, img):
        return self.soft_dilate(self.soft_erode(img))

    def forward(self, img):
        img1 = self.soft_open(img)
        skel = F.relu(img - img1)
        for _ in range(self.num_iter):
            img = self.soft_erode(img)
            img1 = self.soft_open(img)
            delta = F.relu(img - img1)
            skel = skel + F.relu(delta - skel * delta)
        return skel
