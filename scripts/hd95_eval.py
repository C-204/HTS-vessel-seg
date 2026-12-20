# hd95_eval.py — HD95 / ASSD 后处理评估列 (审计维度补充: 表面距离轴)
# 定义: 表面体素 = mask 减 6-邻域腐蚀; 双向表面距离 (pred表面→GT表面 ∪ GT表面→pred表面)
#   池化后取 95 分位 = HD95 (mm, EDT 各向异性感知 sampling=spacing), 均值 = ASSD。
# 前景 = 标签 {1,2} 并集 (与主表 dice 族同口径); 空预测/空 GT → NaN (防御)。
# 纯后处理: 直接读 preds3d 的 nii.gz, 不重训不重推; 59 例 ≈ 5 分钟/臂。
# 用法:
#   python hd95_eval.py --pred $Z/preds3d/unet_1000ep --gt $GT --out $Z/eval_results_59/unet_1000ep/hd95.csv --case-list $Z/test59.txt
import argparse
import csv
import os

import numpy as np
import SimpleITK as sitk
from scipy import ndimage


def surface_voxels(mask):
    """表面体素 = mask − 6-邻域腐蚀(mask)."""
    er = ndimage.binary_erosion(mask, structure=ndimage.generate_binary_structure(3, 1))
    return mask & ~er


def hd95_assd(pred, gt, spacing):
    ps, gs = surface_voxels(pred), surface_voxels(gt)
    if not ps.any() or not gs.any():
        return float('nan'), float('nan')
    d_to_gt = ndimage.distance_transform_edt(~gs, sampling=spacing)
    d_to_pred = ndimage.distance_transform_edt(~ps, sampling=spacing)
    both = np.concatenate([d_to_gt[ps], d_to_pred[gs]])
    return float(np.percentile(both, 95)), float(both.mean())


def read_fg(path):
    a = sitk.GetArrayFromImage(sitk.ReadImage(path))
    fg = np.isin(a, (1, 2))
    sp = sitk.ReadImage(path).GetSpacing()          # (x, y, z) mm
    return fg, (sp[2], sp[1], sp[0])                # → (z, y, x) 与数组轴序对齐


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--pred', required=True)
    ap.add_argument('--gt', required=True)
    ap.add_argument('--out', required=True, help='输出 CSV 路径')
    ap.add_argument('--case-list', default='', help='案例白名单 txt (不带后缀); 空=全目录')
    a = ap.parse_args()

    if a.case_list and os.path.isfile(a.case_list):
        cases = [l.strip() for l in open(a.case_list, encoding='utf-8') if l.strip()]
    else:
        cases = [os.path.basename(p)[:-7] for p in sorted(os.listdir(a.pred)) if p.endswith('.nii.gz')]
    rows = []
    for i, c in enumerate(cases, 1):
        pp, gp = os.path.join(a.pred, c + '.nii.gz'), os.path.join(a.gt, c + '.nii.gz')
        if not (os.path.isfile(pp) and os.path.isfile(gp)):
            print(f'[{i}/{len(cases)}] {c}: 缺文件跳过', flush=True)
            continue
        pred, sp = read_fg(pp)
        gt, _ = read_fg(gp)
        h95, assd = hd95_assd(pred, gt, sp)
        rows.append((c, h95, assd))
        flag = '' if h95 == h95 else ' (NaN: 空预测/GT)'
        print(f'[{i}/{len(cases)}] {c}: HD95={h95:.2f}mm ASSD={assd:.2f}mm{flag}', flush=True)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, 'w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['case', 'hd95_mm', 'assd_mm'])
        w.writerows(rows)
    vals = [r[1] for r in rows if r[1] == r[1]]
    print(f'==== 汇总 ({len(vals)} 例有效) ====')
    print(f'HD95: mean {np.mean(vals):.2f}mm  median {np.median(vals):.2f}mm  p90 {np.percentile(vals, 90):.2f}mm')
    a2 = [r[2] for r in rows if r[2] == r[2]]
    print(f'ASSD: mean {np.mean(a2):.2f}mm  median {np.median(a2):.2f}mm')
    print(f'CSV → {a.out}')


if __name__ == '__main__':
    main()
