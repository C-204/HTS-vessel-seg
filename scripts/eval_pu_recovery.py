#!/usr/bin/env python3
# eval_pu_recovery.py — PU 弱 GT 臂三方恢复评估 (腐蚀设计, 2026-11-15)
# 三方 = 弱化版 GT (现算 erode(full GT)) / 弱 GT 训练模型的预测 / 完整真实 GT
# 判读逻辑 (用户 2026-11-15 确认): 预测贴弱 GT = 忠实复刻弱监督 (没发现);
#   预测向完整 GT 靠 = 发现成立。直读指标 = recall-on-removed (预测命中"被腐蚀移除区域"
#   的比例) — dice 对完整 GT 会给干净子集发红利 (2f/(1+f)), 不能区分零恢复与全恢复, 故只作参照列。
# 指标 (逐例):
#   dice_full       : 预测 vs 完整 GT (union) — 标准可比列 (与七件套同口径)
#   dice_weak       : 预测 vs 现算弱化 GT (union) — "复刻弱监督"程度
#   rec_removed     : |pred ∩ removed| / |removed| — ★发现率主指标 (零恢复=0, 完美重建=1)
#   prec_removed    : |pred ∩ removed| / |pred| — 预测中落在移除领地的份额
#   分带 rec_removed: removed 区按完整 GT 的骨架归因分带 (thin=枝条发现 / med,thick=口径重建),
#     thin 带的 removed = 被腐蚀消灭的细枝 (拓扑发现), med/thick 带的 removed = 削掉的外壁 (口径重建)
# 用法 (对任意臂的预测目录; normal 臂跑同脚本 = 恢复率的分母锚):
#   python eval_pu_recovery.py --pred $Z/preds3d/base_pudbase_1000ep --gt $GT \
#     --out $Z/eval_results_59/pu_recovery/base_pudbase.json --r-mm 1.0 --case-list $Z/test59.txt
# 依赖: 复用 make_attr_maps.compute_attr (分带), scipy EDT, SimpleITK。~12 min (59 例, Pool 8)。
import argparse
import csv
import json
import os
import sys
from multiprocessing import Pool

import numpy as np
from scipy import ndimage
import SimpleITK as sitk

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import make_attr_maps as mam                      # 复用 compute_attr (lee 骨架+EDT+归因)


def _one(args):
    (case, pred_path, gt_path, spacing_zyx, r_mm, thin_mm, med_mm) = args
    try:
        gt_a = sitk.GetArrayFromImage(sitk.ReadImage(gt_path)).astype(np.int16)
        pred_a = sitk.GetArrayFromImage(sitk.ReadImage(pred_path)).astype(np.int16)
        if gt_a.shape != pred_a.shape:
            return case, None, f"GT{gt_a.shape} vs 预测{pred_a.shape} 形状不一致"
        fg_gt = (gt_a == 1) | (gt_a == 2)
        fg_pred = (pred_a == 1) | (pred_a == 2)
        # 弱化参照 (现算): 与训练端 erode 模式逐位同判据 (EDT < r_mm 移除)
        edt = ndimage.distance_transform_edt(fg_gt, sampling=spacing_zyx)
        removed = fg_gt & (edt < r_mm)
        weak_gt = gt_a.copy()
        weak_gt[removed] = 0
        fg_weak = (weak_gt == 1) | (weak_gt == 2)
        n_rm = int(removed.sum())

        def dice(p, g):
            denom = int(p.sum()) + int(g.sum())
            return float(2 * int((p & g).sum()) / denom) if denom else float("nan")

        d_full = dice(fg_pred, fg_gt)
        d_weak = dice(fg_pred, fg_weak)
        rec = float(int((fg_pred & removed).sum()) / n_rm) if n_rm else float("nan")
        prec = float(int((fg_pred & removed).sum()) / int(fg_pred.sum())) if fg_pred.any() else float("nan")
        # 分带恢复: removed 区按完整 GT 骨架归因分带
        attr, _ = mam.compute_attr(gt_a, spacing_zyx, thin_mm, med_mm)
        band_rec = {}
        for b, name in ((1, "thin"), (2, "med"), (3, "thick")):
            rk = removed & (attr == b)
            n = int(rk.sum())
            band_rec[name] = {"removed_vox": n,
                              "recall": float(int((fg_pred & rk).sum()) / n) if n else float("nan")}
        return case, {"dice_full": d_full, "dice_weak": d_weak, "rec_removed": rec,
                      "prec_removed": prec, **{f"rec_{k}": v["recall"] for k, v in band_rec.items()},
                      **{f"removed_{k}": v["removed_vox"] for k, v in band_rec.items()},
                      "removed_total": n_rm, "fg_gt": int(fg_gt.sum())}, "ok"
    except Exception as e:                                   # 单例失败不炸池
        return case, None, f"{type(e).__name__}: {e}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True, help="预测 nii.gz 目录 (nnUNetv2_predict 输出)")
    ap.add_argument("--gt", required=True, help="完整 GT 目录 (labelsTs)")
    ap.add_argument("--out", required=True, help="输出 JSON 路径 (逐例 CSV 同目录)")
    ap.add_argument("--r-mm", type=float, default=1.0, help="弱化腐蚀半径 (须与训练端一致)")
    ap.add_argument("--thin-mm", type=float, default=1.5)
    ap.add_argument("--med-mm", type=float, default=3.0)
    ap.add_argument("--case-list", default="", help="白名单 txt (不带后缀); 空=GT 全目录")
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--tag", default="", help="汇总显示用臂名")
    a = ap.parse_args()
    allow = None
    if a.case_list:
        with open(a.case_list) as f:
            allow = {ln.strip() for ln in f if ln.strip()}
    gts = sorted(f for f in os.listdir(a.gt) if f.endswith(".nii.gz"))
    tasks = []
    for g in gts:
        case = g[:-len(".nii.gz")]
        if allow is not None and case not in allow:
            continue
        pp = os.path.join(a.pred, case + ".nii.gz")
        if not os.path.isfile(pp):
            print(f"[跳过] {case}: 缺预测", flush=True)
            continue
        img = sitk.ReadImage(os.path.join(a.gt, g))
        sp = img.GetSpacing()                            # (x,y,z)
        tasks.append((case, pp, os.path.join(a.gt, g),
                      (sp[2], sp[1], sp[0]), a.r_mm, a.thin_mm, a.med_mm))
    print(f"[pu-recovery] {len(tasks)} 例 | r={a.r_mm}mm | pred={a.pred}", flush=True)

    rows, errors = [], []
    with Pool(a.workers) as pool:
        for i, (case, rec, msg) in enumerate(pool.imap_unordered(_one, tasks)):
            if rec is None:
                errors.append((case, msg))
                print(f"[{i+1}/{len(tasks)}] ERR {case}: {msg}", flush=True)
                continue
            rows.append({"case": case, **rec})
            print(f"[{i+1}/{len(tasks)}] {case}: dice_full={rec['dice_full']:.4f} "
                  f"dice_weak={rec['dice_weak']:.4f} ★rec_removed={rec['rec_removed']:.4f} "
                  f"(thin {rec['rec_thin']:.3f} / med {rec['rec_med']:.3f} / "
                  f"thick {rec['rec_thick']:.3f})", flush=True)
    if errors:
        print(f"[ABORT] {len(errors)} 例失败:", errors[:10])
        sys.exit(1)

    def m(k):
        v = [r[k] for r in rows if r[k] == r[k]]
        return float(np.mean(v)) if v else float("nan")

    tag = a.tag or os.path.basename(os.path.normpath(a.pred))
    summary = {k: m(k) for k in ("dice_full", "dice_weak", "rec_removed", "prec_removed",
                                 "rec_thin", "rec_med", "rec_thick")}
    print(f"\n==== PU 恢复评估汇总 [{tag}] ({len(rows)} 例, r={a.r_mm}mm) ====")
    print(f"dice_full    = {summary['dice_full']:.4f}   (vs 完整 GT — 跨臂可比参照列, 有子集红利勿单独判读)")
    print(f"dice_weak    = {summary['dice_weak']:.4f}   (vs 现算弱化 GT — 复刻弱监督程度)")
    print(f"★rec_removed = {summary['rec_removed']:.4f}   (发现率主指标: 零恢复≈0, 完美重建≈1, 无子集红利)")
    print(f"prec_removed = {summary['prec_removed']:.4f}   (预测落在移除领地的份额)")
    print(f"分带发现: thin(枝条发现)={summary['rec_thin']:.4f}  med(口径重建)={summary['rec_med']:.4f}  "
          f"thick(口径重建)={summary['rec_thick']:.4f}")
    outp = os.path.abspath(a.out)
    os.makedirs(os.path.dirname(outp), exist_ok=True)
    summary["meta"] = {"pred": a.pred, "r_mm": a.r_mm, "n": len(rows), "tag": tag}
    with open(outp, "w", encoding="utf-8") as f:
        json.dump({"summary": summary, "rows": rows}, f, ensure_ascii=False, indent=1)
    csvp = outp[:-5] + "_percase.csv" if outp.endswith(".json") else outp + ".csv"
    with open(csvp, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"JSON → {outp}\nCSV  → {csvp}")


if __name__ == "__main__":
    main()
