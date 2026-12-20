#!/usr/bin/env python3
# wilcoxon_pairs.py — 逐例配对 Wilcoxon 符号秩检验 (单口径), 族内 Holm 校正
# 用法: python wilcoxon_pairs.py CSV_A CSV_B [CSV_C CSV_D ...]
#   每两个 CSV 为一组配对: A=对照在前, B=方法在后; CSV = eval_stratified_3d 的逐例明细 (<out>/<tag>/<tag>.csv)
# 读数: Δmed = 逐例配对差值的中位数 median(B−A) —— dice/sens/recall/cldice/endpt 族正值=B 更好;
#   betti0_err 例外: 正值 = B 更差(连通误差升高)。p_holm<0.05 标 *。
# 口径史: 论文 2026-11-28 起为单口径 (Wilcoxon+Holm, 配对 t 已删); 2026-12-13 本脚本同步删去配对 t
#   两列与 † 标记 —— Wilcoxon p 值与 Holm 校正族 (METRICS 9 项) 不变, 与旧版逐位一致。
#   ⚠️ 2026-12-13 分带口径修正 (r==3.0 归 thick) 后, 一对 CSV 必须取自同一口径的根目录
#      (旧根目录 eval_results_59 对 eval_results_59, 新根目录 *_r3 对 *_r3): recall_med/recall_thick
#      跨口径不可比。脚本按根目录名识别口径, 跨口径配对会打警告 (不中止, 便于查阅历史输出)。
import csv
import os
import sys

import numpy as np
from scipy.stats import wilcoxon

METRICS = ["dice", "dice_thin", "cldice_thin", "sens_thin", "recall_thin",
           "recall_med", "recall_thick", "endpt_recall", "betti0_err",
           "hd95_mm"]


def load(path):
    rows = {}
    with open(path) as f:
        for r in csv.DictReader(f):
            rows[r["case"]] = {k: float(v) for k, v in r.items()
                               if k != "case" and v not in ("", None)}
    return rows


def holm(p):
    order = np.argsort(p)
    m = len(p)
    out = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        out[idx] = min(1.0, run)
    return out


def protocol_of(path):
    """CSV 所在的结果根目录口径: 根目录名以 eval_results 开头, 以 _r3 结尾 = 分带修正后口径, 否则 = 旧口径。
    向上找不到这样的目录时返回 '' (不参与跨口径判断)。"""
    d = os.path.dirname(os.path.normpath(os.path.abspath(path)))
    while True:
        base = os.path.basename(d)
        if base.startswith("eval_results"):
            return "r3" if base.endswith("_r3") else "old"
        parent = os.path.dirname(d)
        if parent == d:
            return ""
        d = parent


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 2 or len(args) % 2:
        sys.exit("用法: wilcoxon_pairs.py CSV_A CSV_B [CSV_C CSV_D ...]  (对照在前, 方法在后)")
    for pa, pb in zip(args[0::2], args[1::2]):
        A, B = load(pa), load(pb)
        common = sorted(set(A) & set(B))
        if len(common) < 10:
            sys.exit(f"[错误] 配对例数过少: {len(common)} ({pa} vs {pb})")
        ta = os.path.basename(os.path.dirname(os.path.normpath(pa))) or pa
        tb = os.path.basename(os.path.dirname(os.path.normpath(pb))) or pb
        print(f"\n===== {ta} (对照) vs {tb} (方法) — {len(common)} 例配对 =====")
        ka, kb = protocol_of(pa), protocol_of(pb)
        if ka and kb and ka != kb:
            print(f"⚠️ 跨口径配对: 对照={ka} / 方法={kb} —— recall_med、recall_thick 两列不可比 "
                  f"(2026-12-13 分带边界修正), 请改用同口径根目录的 CSV")
        print(f"{'metric':>14s} {'med_A':>8s} {'med_B':>8s} {'Δmed':>8s} "
              f"{'B>A':>4s} {'B<A':>4s} {'p_wilc':>10s} {'p_holm':>10s}")
        ps, rows = [], []
        for m in METRICS:
            if m not in A[common[0]] or m not in B[common[0]]:
                print(f"{m:>14s}  [列缺失, 跳过]")
                continue
            a = np.array([A[c][m] for c in common])
            b = np.array([B[c][m] for c in common])
            d = b - a
            if np.allclose(d, 0):
                pw = 1.0
            else:
                pw = float(wilcoxon(a, b).pvalue)
                if not np.isfinite(pw):
                    pw = 1.0
            ps.append(pw)
            rows.append((m, float(np.median(a)), float(np.median(b)), float(np.median(d)),
                         int((b > a).sum()), int((b < a).sum()), pw))
        hw = holm(np.array(ps))
        for (m, ma, mb, dm, w, l, pw), pw_h in zip(rows, hw):
            flag = " *" if pw_h < 0.05 else ""
            print(f"{m:>14s} {ma:8.4f} {mb:8.4f} {dm:+8.4f} {w:4d} {l:4d} {pw:10.2e} {pw_h:10.2e}{flag}")
    print("\n读数: Δmed = 逐例配对差值的中位数 median(B−A)（非中位数之差）; betti0_err 正值=变差")
    print("     p_wilc/p_holm = Wilcoxon 符号秩 + 族内 Holm 校正"
          "（可用列组成指标族；若合并了 hd95_mm 则为论文 10 项族）, 标 * = p_holm<0.05")


if __name__ == "__main__":
    main()
