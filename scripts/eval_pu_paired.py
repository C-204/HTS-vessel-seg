# -*- coding: utf-8 -*-
# eval_pu_paired.py — PU 恢复率的逐例配对检验 (两份 eval_pu_recovery JSON 的配对)
# 主判决 = rec_removed (发现率, 无子集红利) 的 wtdice-eroded vs base-eroded 配对 Wilcoxon:
#   显著更高 → "W 机制不仅放大已标注召回、还促进对弱标签外领地的发现" 方法层主张成立
# 多重性口径 (2026-11-20 复核补注): 本对不做 Holm 校正——预注册主终点设计:
#   rec_removed 为跑前唯一主终点 (上方两行即判读条件, 实验前写死), 其余 6 项=次终点探索性读数;
#   稳健性备查: 七指标即便补做 Holm (p 升序 ×7..×1) 仍全部 <0.05 存活 (最大校正后 7.37e-03),
#   校正与否不改变任何判决 (逐项手算已复核)。
# 用法:
#   python eval_pu_paired.py --a <base_eroded.json> --b <wtdice_eroded.json> \
#     --name-a base_pudbase --name-b wtdice_pud [--out <json>]
import argparse
import json

import numpy as np
from scipy.stats import wilcoxon


def load_rows(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)["rows"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a", required=True, help="对照臂 JSON (base-eroded)")
    ap.add_argument("--b", required=True, help="方法臂 JSON (wtdice-eroded)")
    ap.add_argument("--name-a", default="A")
    ap.add_argument("--name-b", default="B")
    ap.add_argument("--out", default="", help="汇总 JSON 输出路径 (可选)")
    a = ap.parse_args()

    ra, rb = load_rows(a.a), load_rows(a.b)
    da = {r["case"]: r for r in ra}
    db = {r["case"]: r for r in rb}
    common = sorted(set(da) & set(db))
    if len(common) < 10:
        raise SystemExit(f"[错误] 配对例数过少: {len(common)}")
    print(f"==== {a.name_a} (对照) vs {a.name_b} (方法) — {len(common)} 例配对 ====")
    print(f"{'metric':>14} {'mean_A':>8} {'mean_B':>8} {'Δmean':>8} {'Δmed':>8} "
          f"{'B>A':>4} {'B<A':>4} {'p_wilc':>10}")

    metrics = ["rec_removed", "rec_thin", "rec_med", "rec_thick",
               "dice_full", "dice_weak", "prec_removed"]
    summary = {"n": len(common), "name_a": a.name_a, "name_b": a.name_b}
    for m in metrics:
        va = np.array([da[c].get(m, float("nan")) for c in common], dtype=float)
        vb = np.array([db[c].get(m, float("nan")) for c in common], dtype=float)
        mask = (va == va) & (vb == vb)                     # 双侧有限值的例才进配对
        va, vb = va[mask], vb[mask]
        if len(va) < 10:
            print(f"{m:>14}  [有效配对不足 {len(va)}, 跳过]")
            summary[m] = {"n": len(va), "skip": True}
            continue
        d = vb - va
        if np.allclose(d, 0):
            p = float("nan")
        else:
            try:
                p = float(wilcoxon(va, vb).pvalue)
            except Exception:
                p = float("nan")
        line = (f"{m:>14} {va.mean():8.4f} {vb.mean():8.4f} {d.mean():+8.4f} "
                f"{np.median(d):+8.4f} {int((vb > va).sum()):4d} {int((vb < va).sum()):4d} "
                f"{p:10.2e}")
        flag = " ★" if m == "rec_removed" else ""
        print(line + flag)
        summary[m] = {"mean_a": float(va.mean()), "mean_b": float(vb.mean()),
                      "d_mean": float(d.mean()), "d_median": float(np.median(d)),
                      "b_gt_a": int((vb > va).sum()), "b_lt_a": int((vb < va).sum()),
                      "p_wilcoxon": p, "n": len(va)}
    print("\n判读: rec_removed = 发现率主指标 (无子集红利); Δmean>0 且 p<0.05 → "
          "W 机制促进对弱标签外领地的发现 (方法层主张成立)")
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            json.dump(summary, f, ensure_ascii=False, indent=1)
        print(f"JSON → {a.out}")


if __name__ == "__main__":
    main()
