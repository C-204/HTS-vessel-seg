#!/usr/bin/env python3
# eval_stratified_3d.py — 3D 肝血管分割评估 (VSNet 重标注 MSD08: 门静脉/肝静脉两类)
#   总体: 血管并集(两类)的 Dice / Sensitivity / Specificity + 逐类 dice/sens (dice_c1, sens_c1, ...)
#   分层: 并集骨架按 EDT 半径(mm, 带 spacing)分带 thin r<--thin-mm / med thin-mm≤r<--med-mm /
#         thick r≥--med-mm, 每档计算 sens / sens_tol / **dice / clDice** (v2 新增) + 逐类×分档 sens (v2 新增)
#         · dice_thin/med/thick (2026-10-12 口径勘定): 管径归因分段全局 dice —— 每体素继承
#           最近骨架点的档位, 三档"完整血管区域"(含管壁)各按总体 dice 同款公式结算 (整管进账,
#           管径低估/外壁增厚直接反映)。原"骨架走廊"(骨架±band-dilate) 口径弃用 (对管径误差失明)。
#         · sens_thin/med/thick = 该档骨架点被预测覆盖的比例 (检出口径, 骨架召回);
#           cldice_thin/med/thick = 带内骨架 clDice (连通构念, 仍用骨架走廊限制, 不重新骨架化)
#         · recall_total/thin/med/thick (2026-10-16 用户立项): 体素级召回 —— GT 血管体素被预测
#           命中的比例。全局版即原 sens 字段 (同一公式, recall_total 为别名); 分带版与 dice_thin
#           同一归因体素集合 (attr 档位, GT 侧整管进账)。与骨架检出口径互补: sens_b 高而
#           recall_b 低 = 该档血管都找到了但只盖住薄薄一层 (严重欠分割); 两者同高 = 找到且盖满。
#         · ⚠️ 容差口径登记 (2026-10-16 代码审查, 保持原行为只登记): ①endpt_recall 硬编码 2 体素
#           容差, 不受 --tol 影响; ②sens_c{i}_{b} 为 tol 容差口径, 与主列 sens_{b} (精确覆盖口径)
#           在同一 CSV 并存 —— 跨行比较注意; 臂间比较同口径, 历史排序不受影响。
#         · 分带 clDice 用全局骨架限制在带内 (召回=带内GT骨架被预测覆盖, 精度=带内预测骨架落在GT上),
#           不重新骨架化 —— 避免带边界截断产生假端点
#         · 逐类×分档 sens: 骨架点按其 GT 标签(HV/PV)归属, 零额外骨架化开销
#   拓扑: clDice (3D 硬骨架, 并集), 端点召回 (26 邻域), 连通分量误差 betti0 (26 连通)
# 依赖: SimpleITK (nnunetv2 环境自带), scipy, skimage
# 用法:
#   python eval_stratified_3d.py --pred preds3d/vessel3d \n#     --gt nnUNet_raw/Dataset010_HepaticVesselPVHV/labelsTs --out eval_results_3d
# 阈值口径: EDT 半径=管径一半; thin<1.5mm 即直径<3mm (≈2×层厚的可信检测下限), med 3–<6mm, thick≥6mm。
# 速度: 每例约 0.5–2 min (3D 骨架化为主), 60 例约 1 h。
# 口径修正 (2026-12-13, 版本 r3; 全臂重评结果写新根目录 *_r3, 与旧 CSV 不混放):
#   分带边界对齐训练端 make_attr_maps.compute_attr (np.digitize) —— r==med_mm (3.0mm) 由 med 改归 thick。
#   修正前评估端 r>med_mm 才归 thick、训练端 r>=med_mm 归 thick, 两端在 r==3.0 处不一致
#   (训练端实测 5.92% 骨架点恰落该值)。影响面仅中带/粗带各列 (r 恰==3.0 的骨架点及其归因体素由
#   med 移入 thick); 细带各列与全局各列逐位不变。CSV 列结构不变。
import argparse
import csv
import glob
import os

import numpy as np
from scipy import ndimage
from skimage.measure import label as cc_label
from skimage.morphology import skeletonize

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

CONN26 = np.ones((3, 3, 3), dtype=bool)
BANDS = ("thin", "med", "thick")


def read_nii(path):
    if sitk is None:
        raise SystemExit("需要 SimpleITK (nnunetv2 环境自带): pip install simpleitk")
    img = sitk.ReadImage(path)
    return sitk.GetArrayFromImage(img), img.GetSpacing()   # array (Z,Y,X), spacing (x,y,z) mm


def skel3d(mask):
    m = mask.astype(bool)
    try:
        return skeletonize(m, method="lee")                # 新版 skimage: 3D 自动选 lee
    except TypeError:                                      # 老版 skimage 回退
        from skimage.morphology import skeletonize_3d
        return skeletonize_3d(m)


def endpoint_mask(skel):
    k = np.ones((3, 3, 3), dtype=np.float32)
    k[1, 1, 1] = 0.0
    nb = ndimage.convolve(skel.astype(np.float32), k, mode="constant")
    return (skel > 0) & (np.abs(nb - 1.0) < 0.5)           # 26 邻域骨架邻居数 == 1


def sens_in(mask, cover, tol_cover):
    n = int(mask.sum())
    if n == 0:
        return float("nan"), float("nan"), 0
    return float(cover[mask].mean()), float(tol_cover[mask].mean()), n


def binary_metrics(p, g):
    tp = int((p & g).sum())
    fp = int((p & ~g).sum())
    fn = int((~p & g).sum())
    dice = 2 * tp / (2 * tp + fp + fn + 1e-8)
    sens = tp / (tp + fn + 1e-8)
    return dice, sens


def evaluate_one(case, pred_path, gt_path, vessel_labels, tumor_label,
                 thin_mm, med_mm, tol, band_dilate):
    gt_a, spacing = read_nii(gt_path)
    pred_a, _ = read_nii(pred_path)
    assert gt_a.shape == pred_a.shape, f"{case}: GT{gt_a.shape} vs 预测{pred_a.shape}"
    valid = np.ones(gt_a.shape, dtype=bool)
    if tumor_label:
        valid &= gt_a != tumor_label     # 非血管组织体素不参与任何统计
    g_union = np.isin(gt_a, vessel_labels) & valid
    p_union = np.isin(pred_a, vessel_labels) & valid
    out = {}
    dice, sens = binary_metrics(p_union, g_union)
    bg = valid & ~g_union
    spec = float((bg & ~p_union).sum() / (bg.sum() + 1e-8))
    out.update(dice=dice, sens=sens, spec=spec)
    out["recall_total"] = sens      # 体素级召回 (GT 前景命中率), 与 sens 同值 — 命名对齐分带 recall_*
    # 逐类 dice/sens (预测里该类标签才算命中)
    for i, lab in enumerate(vessel_labels, start=1):
        d_c, s_c = binary_metrics((pred_a == lab) & valid, (gt_a == lab) & valid)
        out[f"dice_c{i}"], out[f"sens_c{i}"] = d_c, s_c
    # 骨架 + mm 半宽 (EDT 采样间距: array 是 (Z,Y,X), spacing 是 (x,y,z))
    skel = skel3d(g_union)
    skel_p = skel3d(p_union)
    edt = ndimage.distance_transform_edt(g_union, sampling=(spacing[2], spacing[1], spacing[0]))
    tol_cover = ndimage.binary_dilation(p_union, structure=CONN26, iterations=tol)
    # ── 分带: sens + dice + clDice + 逐类 sens ──
    # 口径 (2026-12-13 修正): 与训练端 make_attr_maps.compute_attr 同一划分函数 np.digitize(r,[thin,med]) ——
    #   thin r<thin / med thin≤r<med / thick r≥med (r==med 归 thick; 修正前评估端 r>med 才归 thick)。
    #   同一份 cls_vol 同时给出骨架分带 (band_sel) 与体素归因 (attr_all), 不再各写一套比较式。
    cls_vol = np.digitize(edt, [thin_mm, med_mm]).astype(np.uint8)   # 全卷 0=thin 1=med 2=thick
    band_sel = {"thin": cls_vol == 0, "med": cls_vol == 1, "thick": cls_vol == 2}
    # ── 管径归因 (2026-10-12 口径勘定): dice_thin/med/thick 改为整管进账的分段全局 dice —
    #    每个体素继承最近骨架点的档位 (骨架点在中心线上, 其 EDT 半径=管径一半), 三档各自的
    #    "完整血管区域" (含管壁) 用与总体 dice 相同的公式结算。动机: 原走廊口径 (骨架±band_dilate)
    #    对管径误差失明 (r=5 体素管被预测成 r=2: 走廊 dice≈1.0, 真实 0.28)。归因壳口径下
    #    管径低估/外壁增厚直接进账。sens/cldice/逐类 sens 仍为骨架走廊口径 (检出/连通构念, 不变)。
    _, skel_idx = ndimage.distance_transform_edt(
        ~skel, sampling=(spacing[2], spacing[1], spacing[0]), return_indices=True)
    attr_all = np.zeros(g_union.shape, np.uint8)
    attr_all[skel] = (cls_vol[skel] + 1).astype(np.uint8)
    attr_all = attr_all[tuple(skel_idx)]               # 每体素 = 最近骨架档位 {1,2,3} (训练端 compute_attr 同构)
    d_id = {"thin": 1, "med": 2, "thick": 3}
    for name, sel_m in band_sel.items():
        skel_band = skel & sel_m                       # 该档骨架(中心线按管径归属)
        s, s_tol, n = sens_in(skel_band, p_union, tol_cover)
        out[f"sens_{name}"], out[f"sens_{name}_tol{tol}"], out[f"n_{name}"] = s, s_tol, n
        m_cal = (attr_all == d_id[name]) & g_union     # 该档血管 GT 侧 (整管进账)
        p_cal = (attr_all == d_id[name]) & p_union     # 预测侧归属 (贴邻 FP 一并进账)
        denom = int(p_cal.sum()) + int(m_cal.sum())
        out[f"dice_{name}"] = float(2 * int((m_cal & p_cal).sum()) / denom) if denom else float("nan")
        n_mc = int(m_cal.sum())
        out[f"recall_{name}"] = float(int((m_cal & p_cal).sum()) / n_mc) if n_mc else float("nan")
        B = ndimage.binary_dilation(skel_band, structure=CONN26, iterations=band_dilate)
        n_sb = int(skel_band.sum())
        r = float((skel_band & p_union).sum()) / n_sb if n_sb else float("nan")
        n_spb = int((skel_p & B).sum())
        prc = float((skel_p & B & g_union).sum()) / n_spb if n_spb else float("nan")
        if r == r and prc == prc and (r + prc) > 0:
            out[f"cldice_{name}"] = float(2 * r * prc / (r + prc + 1e-8))
        else:
            out[f"cldice_{name}"] = float("nan")
        for i, lab in enumerate(vessel_labels, start=1):
            m_c = skel_band & (gt_a == lab)            # 骨架体素按 GT 类别归属
            out[f"sens_c{i}_{name}"] = float(tol_cover[m_c].mean()) if m_c.sum() else float("nan")
    # 端点 + 全局 clDice + betti0 (并集)
    end_m = endpoint_mask(skel)
    tol2 = ndimage.binary_dilation(p_union, structure=CONN26, iterations=2)
    out["endpt_recall"] = float(tol2[end_m].mean()) if end_m.sum() else float("nan")
    out["n_endpts"] = int(end_m.sum())
    tprec = ((skel_p & g_union).sum() + 1.0) / (skel_p.sum() + 1.0)
    trec = ((skel & p_union).sum() + 1.0) / (skel.sum() + 1.0)
    out["cldice"] = float(2 * tprec * trec / (tprec + trec + 1e-8))
    out["ncc_pred"] = int(cc_label(p_union, connectivity=3).max()) if p_union.any() else 0
    out["ncc_gt"] = int(cc_label(g_union, connectivity=3).max()) if g_union.any() else 0
    out["betti0_err"] = abs(out["ncc_pred"] - out["ncc_gt"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测 nii.gz 目录")
    ap.add_argument("--gt", required=True, help="GT nii.gz 目录 (物理测试集用 labelsTs)")
    ap.add_argument("--out", default="eval_results_3d", help="输出目录")
    ap.add_argument("--vessel-labels", default="1,2", help="血管标签值列表 (默认肝静脉=1, 门静脉=2)")
    ap.add_argument("--tumor-label", type=int, default=0, help="从统计中排除的标签值; 0=不排除")
    ap.add_argument("--thin-mm", type=float, default=1.5, help="thin 档半径上限 (mm), 即直径<3mm")
    ap.add_argument("--med-mm", type=float, default=3.0,
                    help="med 档半径上限 (mm), 即直径<6mm; r 恰等于此值归 thick (与训练端同约定)")
    ap.add_argument("--tol", type=int, default=2, help="分层召回的容差膨胀 (体素)")
    ap.add_argument("--band-dilate", type=int, default=2, help="分带评估带 = 该档骨架膨胀的体素数")
    ap.add_argument("--case-list", default="", help="案例白名单 txt (每行一个 case 名, 不带 .nii.gz)")
    ap.add_argument("--max-cases", type=int, default=0, help="调试用: 只评前 N 例; 0=全部")
    args = ap.parse_args()
    vessel_labels = tuple(int(x) for x in args.vessel_labels.split(",") if x.strip())
    print(f"[口径 r3 / 2026-12-13] 分带: thin r<{args.thin_mm} / med {args.thin_mm}≤r<{args.med_mm} / "
          f"thick r≥{args.med_mm} (与训练端 make_attr_maps 同一划分 np.digitize; r=={args.med_mm} 归 thick)",
          flush=True)
    os.makedirs(args.out, exist_ok=True)

    allow = None
    if args.case_list:
        with open(args.case_list) as f:
            allow = {ln.strip() for ln in f if ln.strip()}

    cols = ["case", "dice", "sens", "spec", "cldice"]
    cols += [f"dice_c{i}" for i in range(1, len(vessel_labels) + 1)]
    cols += [f"sens_c{i}" for i in range(1, len(vessel_labels) + 1)]
    for b in BANDS:
        cols += [f"dice_{b}", f"cldice_{b}", f"sens_{b}", f"sens_{b}_tol{args.tol}"]
    cols += [f"sens_c{i}_{b}" for i in range(1, len(vessel_labels) + 1) for b in BANDS]
    cols += ["recall_total", "recall_thin", "recall_med", "recall_thick"]
    cols += ["endpt_recall", "n_thin", "n_med", "n_thick", "n_endpts",
             "ncc_pred", "ncc_gt", "betti0_err"]
    rows, done = [], 0
    for gt_path in sorted(glob.glob(os.path.join(args.gt, "*.nii.gz"))):
        case = os.path.basename(gt_path)[: -len(".nii.gz")]
        if allow is not None and case not in allow:
            continue
        if args.max_cases and done >= args.max_cases:
            break
        pred_path = os.path.join(args.pred, case + ".nii.gz")
        if not os.path.exists(pred_path):
            print(f"[跳过] {case}: 找不到预测 {pred_path}")
            continue
        r = evaluate_one(case, pred_path, gt_path, vessel_labels, args.tumor_label,
                         args.thin_mm, args.med_mm, args.tol, args.band_dilate)
        rows.append({"case": case, **r})
        done += 1
        print(f"{case}: dice={r['dice']:.4f} clDice={r['cldice']:.4f} "
              f"thin: d={r['dice_thin']:.3f}/s={r['sens_thin']:.3f} "
              f"med: d={r['dice_med']:.3f}/s={r['sens_med']:.3f} "
              f"thick: d={r['dice_thick']:.3f}/s={r['sens_thick']:.3f} "
              f"endpt={r['endpt_recall']:.4f} b0err={r['betti0_err']}")

    def mean(k):
        v = [r[k] for r in rows if not (isinstance(r[k], float) and np.isnan(r[k]))]
        return float(np.mean(v)) if v else float("nan")

    print(f"\n========== 汇总 ({len(rows)} 例, 血管标签 {vessel_labels}; 口径 r3: thin<{args.thin_mm} / "
          f"med [{args.thin_mm},{args.med_mm}) / thick≥{args.med_mm}) ==========")
    for k in cols[1:]:
        v = mean(k)
        if k.startswith("n_"):
            print(f"{k:>22s}: {v:.1f}   (骨架体素均值 — 分带分布自检)")
        elif v == v:
            print(f"{k:>22s}: {v:.4f}")
    csv_path = os.path.join(args.out, os.path.basename(os.path.normpath(args.pred)) + ".csv")
    with open(csv_path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in rows:
            w.writerow({c: r.get(c, "") for c in cols})
    print(f"\n逐例明细已写入: {csv_path}")


if __name__ == "__main__":
    main()
