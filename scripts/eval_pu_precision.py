# -*- coding: utf-8 -*-
# eval_pu_precision.py — 越界体素真血管精度精确化 (从 eval_pu_recovery 的 percase JSON 推导)
# 定义: 越界体素 = 预测前景 ∩ 弱GT之外, 分解为:
#   ① pred ∩ removed   = 越界且落在完整 GT 血管上 (真发现, GT 可裁决)
#   ② pred ∩ GT背景     = 越界且不在血管上 (臆造/血管壁/未标注血管——GT 不可裁决)
#   越界真血管精度 = ① / (① + ②) ——"模型画出弱 GT 之外的体素里, 多少比例是真血管"
# 推导链 (全部量来自 percase JSON 的已存字段):
#   |pred∩removed| = rec_removed × removed_total
#   |pred|         = |pred∩removed| / prec_removed
#   |pred∩weak|    = dice_weak × (|pred| + |weak|) / 2,  |weak| = fg_gt − removed_total
#   |pred∩GT背景|  = |pred| − |pred∩weak| − |pred∩removed|
# 输出: 逐例 CSV + 两臂(或多臂)汇总对比 + 分布分位数。
# 用法:
#   python eval_pu_precision.py --json <recovery.json> [--json <recovery2.json> ...] [--out <csv>]
#   (每个 --json 一条臂; 建议传 base_pudbase_best / wtdice_pud_best / 两个 normal 锚共四条)
import argparse
import csv
import json
import os

import numpy as np


def derive(path):
    with open(path, encoding="utf-8") as f:
        rows = json.load(f)["rows"]
    out = {}
    for r in rows:
        rec, prec = r["rec_removed"], r["prec_removed"]
        rm, fg = r["removed_total"], r["fg_gt"]
        dw = r["dice_weak"]
        if prec <= 0 or rm <= 0 or dw != dw:
            continue                                     # 缺失效字段(空预测等)跳过
        p_hit = rec * rm                                 # |pred∩removed|
        p_all = p_hit / prec                             # |pred|
        weak = fg - rm                                   # |weak|
        p_weak = dw * (p_all + weak) / 2.0               # |pred∩weak| (dice_weak 定义反解)
        p_out = p_all - p_weak                           # 越界体素 (弱 GT 之外)
        p_bg = p_out - p_hit                             # ② 越界且在 GT 背景
        if p_out <= 0:
            continue
        out[r["case"]] = {"prec_real": p_hit / p_out,    # ★越界真血管精度
                          "p_out": p_out, "p_hit": p_hit, "p_bg": p_bg,
                          "rec_removed": rec, "prec_removed": prec}
    return out


def summarize(tag, d):
    v = np.array([d[c]["prec_real"] for c in sorted(d)])
    q = np.percentile(v, [10, 25, 50, 75, 90])
    return {"tag": tag, "n": len(v), "mean": float(v.mean()), "median": float(np.median(v)),
            "p10": float(q[0]), "p25": float(q[1]), "p50": float(q[2]),
            "p75": float(q[3]), "p90": float(q[4]),
            "share_gt40": float((v > 0.4).mean()), "share_gt60": float((v > 0.6).mean())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", nargs="+", required=True, help="eval_pu_recovery 的 percase JSON (可多条臂)")
    ap.add_argument("--out", default="", help="逐例合并 CSV 输出路径 (可选)")
    a = ap.parse_args()

    arms = {}
    for jp in a.json:
        with open(jp, encoding="utf-8") as f:
            tag = json.load(f)["summary"]["meta"].get("tag") or os.path.basename(jp)
        arms[tag] = derive(jp)
        s = summarize(tag, arms[tag])
        print(f"\n==== [{tag}] 越界真血管精度 ({s['n']} 例有效) ====")
        print(f"mean={s['mean']:.4f}  median={s['median']:.4f}")
        print(f"分位: p10={s['p10']:.3f} p25={s['p25']:.3f} p50={s['p50']:.3f} "
              f"p75={s['p75']:.3f} p90={s['p90']:.3f}")
        print(f"精度>0.4 的例占比 {s['share_gt40']:.1%} | >0.6 占比 {s['share_gt60']:.1%}")

    print("\n==== 臂间对比 (越界真血管精度 mean / median) ====")
    for tag, s in ((t, summarize(t, d)) for t, d in arms.items()):
        print(f"{tag:>28}: {s['mean']:.4f} / {s['median']:.4f}")

    if a.out:
        allcases = sorted(set().union(*(d.keys() for d in arms.values())))
        with open(a.out, "w", newline="", encoding="utf-8") as f:
            w = csv.writer(f)
            head = ["case"] + [f"{t}_prec_real" for t in arms]
            w.writerow(head)
            for c in allcases:
                w.writerow([c] + [arms[t].get(c, {}).get("prec_real", "") for t in arms])
        print(f"逐例合并 CSV → {a.out}")


if __name__ == "__main__":
    main()
