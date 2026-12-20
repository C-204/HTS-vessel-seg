#!/usr/bin/env python3
# make_attr_maps.py — 预归因图生成 + 注入 (方案1 离线环节; 写预处理 seg 文件的第 2 通道)
#
# 对每个预处理 case (seg 文件即训练分辨率 GT 本体 = 训练 loss 所见, 无需 gt_segmentations):
#   1) 读 seg 通道 0 (标签 {0,1,2}); spacing/patch_size 取自 nnUNetPlans.json 的对应 configuration
#      (nnUNetv2 约定: 存储数组轴序与 configuration spacing 轴序一一对应)
#   2) lee 骨架 → EDT(mm) 半径 → 骨架点归类 thin<1.5 / med 1.5-3 / thick>3 (评估端同款口径)
#   3) 最近骨架点归因 → attr ∈ {0=背景, 1=thin, 2=med, 3=thick}; attr>0 ⟺ fg>0 (足迹不变量, 构造保证)
#   4) 注入 seg 第 2 通道, 支持三种 nnUNetv2 存储后端:
#        xxx.npz        (压缩原始件, npz+解包 npy 并存时二者都写)
#        xxx_seg.npy    (numpy 解包布局)
#        xxx_seg.b2nd   (Blosc2 解包布局 — 用 nnUNetv2 自己的 comp_blosc2_params 镜像分块参数)
#      原子写 (tmp + os.replace), 幂等 (已是 2 通道则重算覆盖, 可换阈值重跑)
#   ⚠️ QC CSV 写到 --preprocessed 根目录而非配置子目录: infer_dataset_class 按文件后缀识别数据集类,
#      配置目录内出现新后缀会断言失败。
#   ⚠️ 注入必须在任何训练臂运行之前或全部结束之后 (运行中的 dataloader 会读到 2 通道 seg 而崩溃)。
# 用法 (云端, 纯 CPU, 建议与其它任务并行):
#   python make_attr_maps.py --preprocessed $Z/nnUNet_preprocessed/Dataset010_HepaticVesselPVHV \
#     --config 3d_fullres --workers 8
#   预览: 加 --dry-run 3 (只算不写)   恢复: --uninject
import argparse
import csv
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
from scipy import ndimage

try:
    import SimpleITK as sitk
except ImportError:
    sitk = None

try:
    import blosc2
except ImportError:
    blosc2 = None

BANDS = ("thin", "med", "thick")


def skel3d(mask):
    from skimage.morphology import skeletonize
    m = mask.astype(bool)
    try:
        return skeletonize(m, method="lee")
    except TypeError:
        from skimage.morphology import skeletonize_3d
        return skeletonize_3d(m)


def compute_attr(gt_labels, spacing, thin_mm, med_mm):
    """gt_labels: 3D 整数标签 {0,1,2} (任意轴序, 与 spacing 同序); 返回 (attr uint8, n_skel) 或 (None, 0)."""
    fg = gt_labels > 0
    if not fg.any():
        return None, 0
    skel = skel3d(fg)
    if not skel.any():
        return None, 0
    edt = ndimage.distance_transform_edt(fg, sampling=tuple(spacing))
    r = edt[skel]                                     # 骨架点半径 mm = 管径一半
    # 边界口径 (2026-10-16 登记 → 2026-10-26 实证+定案): digitize 的 r>=med_mm 归 thick 与评估端
    # eval_stratified_3d 的 r>med_mm 归 thick 在 r==3.0 处不同。count_r3_boundary.py 实测: 243 例
    # 691407 骨架点中 40949 (5.92%) 精确=3.0 (EDT z 向 spacing 1.5mm 二进制精确, 2×1.5=3.0)。
    # 用户定案: 保持 digitize 原语义不改 — 全项目单口径 (含未来 5-fold 重注入), 臂间完全一致;
    # 差异仅相邻带归属平移、不影响臂间对比与全局指标, 论文作敏感性声明一句。
    cls = (np.digitize(r, [thin_mm, med_mm]) + 1).astype(np.uint8)   # 1/2/3
    _, idx = ndimage.distance_transform_edt(~skel, sampling=tuple(spacing), return_indices=True)
    attr = np.zeros(fg.shape, np.uint8)
    attr[skel] = cls
    attr = attr[tuple(idx)].astype(np.uint8)
    attr[~fg] = 0                                     # 足迹不变量: attr>0 ⟺ fg>0
    return attr, int(skel.sum())


def case_of(seg_file):
    """(case 名, 存储后端) — npz=xxx.npz / npy=xxx_seg.npy / b2nd=xxx_seg.b2nd."""
    b = os.path.basename(seg_file)
    if b.endswith(".npz"):
        return b[:-4], "npz"
    if b.endswith("_seg.npy"):
        return b[:-8], "npy"
    if b.endswith("_seg.b2nd"):
        return b[:-9], "b2nd"
    raise ValueError(f"无法识别的 seg 文件: {seg_file}")


def read_seg(seg_file, mode):
    if mode == "npz":
        return np.load(seg_file)["seg"]
    if mode == "npy":
        return np.load(seg_file)
    return blosc2.open(seg_file, mode="r")[:]          # Blosc2 → numpy


def write_seg(seg_file, mode, seg2, npz_dict=None):
    """原子写回. npz 需传入原 dict 的其它键 (data 等)."""
    if mode == "npz":
        tmp = seg_file + ".tmp.npz"     # savez_compressed 会给不以 .npz 结尾的名字追加后缀
        np.savez_compressed(tmp, **npz_dict, seg=seg2)
        os.replace(tmp, seg_file)
    elif mode == "npy":
        tmp = seg_file + ".tmp.npy"
        np.save(tmp, seg2)
        os.replace(tmp, seg_file)
    else:
        kw = {}
        try:                             # 镜像 nnUNetv2 的分块参数 (读取路径与训练一致)
            from nnunetv2.training.dataloading.nnunet_dataset import comp_blosc2_params
            blocks, chunks = comp_blosc2_params(seg2.shape, tuple(g_patch_size))
            kw = dict(chunks=chunks, blocks=blocks)
        except Exception:
            pass                          # nnunetv2 不可导入时退回 blosc2 自动分块 (仅影响读速)
        tmp = seg_file + ".tmp.b2nd"
        blosc2.asarray(np.ascontiguousarray(seg2), urlpath=tmp,
                       cparams={"codec": blosc2.Codec.LZ4HC, "clevel": 5, "nthreads": 4}, **kw)
        os.replace(tmp, seg_file)


g_patch_size = (128, 128, 128)     # write_seg 用 (进程内只读, 由 main 设置)
# ⚠️ 平台登记 (2026-10-16 代码审查): 全局变量传多进程仅 Linux fork 语义安全 (实际部署环境);
#    Windows spawn 下子进程会重置回默认 (128,128,128) → b2nd 分块参数错。跨平台复用前需改为
#    initializer/args 或 partial 传参。


def process_case(args):
    (seg_file, spacing, thin_mm, med_mm, dry_run) = args
    case, mode = case_of(seg_file)
    t0 = time.time()
    seg = read_seg(seg_file, mode)
    if seg.ndim != 4 or seg.shape[0] > 2:
        return case, None, f"seg 形状异常 {seg.shape} ({mode})"
    gt = seg[0]                                       # 训练分辨率标签 (即训练 loss 所见)
    attr, n_skel = compute_attr(gt, spacing, thin_mm, med_mm)
    if attr is None:
        return case, {"fg": int((gt > 0).sum()), "n_skel": 0, "thin": 0, "med": 0, "thick": 0,
                      "wrote": False}, "空前景/空骨架, 跳过注入"
    counts = {"fg": int((gt > 0).sum()), "n_skel": n_skel,
              "thin": int((attr == 1).sum()),
              "med": int((attr == 2).sum()),
              "thick": int((attr == 3).sum())}
    counts["spacing_xyz"] = "%.3f,%.3f,%.3f" % tuple(spacing)
    counts["perm"] = "(same-array)"
    wrote = False
    if not dry_run:
        seg2 = np.concatenate([seg[:1], attr[None].astype(seg.dtype)], 0)
        if mode == "npz":
            d = np.load(seg_file)
            keys = {k: d[k] for k in d.files if k != "seg"}
            d.close()                                 # 先关句柄再原子替换 (Windows 句柄锁)
            write_seg(seg_file, mode, seg2, npz_dict=keys)
            seg_npy = seg_file[:-4] + "_seg.npy"      # 解包副本并存时一并写入
            if os.path.exists(seg_npy):
                s = np.load(seg_npy)
                write_seg(seg_npy, "npy",
                          np.concatenate([s[:1], attr[None].astype(s.dtype)], 0))
        else:
            write_seg(seg_file, mode, seg2)
        wrote = True
    counts["wrote"] = wrote
    return case, counts, f"{time.time() - t0:.1f}s"


def _uninject_one(p):
    """uninject 单例: 剥离第 2 通道恢复单通道 (无损幂等). 模块级 — Pool 多进程要求可 pickle."""
    case, mode = case_of(p)
    seg = read_seg(p, mode)
    if seg.shape[0] == 1:
        return f"[skip] {case} 已是单通道"
    seg1 = np.ascontiguousarray(seg[:1])          # 通道 0 逐比特保留 (无损)
    if mode == "npz":
        d = np.load(p)
        keys = {k: d[k] for k in d.files if k != "seg"}
        d.close()
        write_seg(p, mode, seg1, npz_dict=keys)
        seg_npy = p[:-4] + "_seg.npy"
        if os.path.exists(seg_npy):
            s = np.load(seg_npy)
            write_seg(seg_npy, "npy", np.ascontiguousarray(s[:1]))
    else:
        write_seg(p, mode, seg1)
    return f"[ok] {case} 恢复单通道 ({mode})"


def main():
    global g_patch_size
    ap = argparse.ArgumentParser(description="预归因图生成 + 注入 (评估端同源带语义)")
    ap.add_argument("--preprocessed", required=True, help="nnUNet_preprocessed/Dataset010_... 目录")
    ap.add_argument("--config", default="3d_fullres")
    ap.add_argument("--thin-mm", type=float, default=1.5)
    ap.add_argument("--med-mm", type=float, default=3.0)
    ap.add_argument("--workers", type=int, default=1)
    ap.add_argument("--dry-run", type=int, default=0, help="只算前 N 例不写 (预览 QC)")
    ap.add_argument("--uninject", action="store_true",
                    help="移除第 2 通道恢复单通道 (A1 训完后、跑任何其它臂之前执行; 无损幂等)")
    args = ap.parse_args()
    if sitk is None:
        raise SystemExit("需要 SimpleITK: pip install simpleitk")

    cfg_dir = os.path.join(args.preprocessed, f"nnUNetPlans_{args.config}")
    npzs = sorted(glob.glob(os.path.join(cfg_dir, "*.npz")))
    segs_npy = sorted(glob.glob(os.path.join(cfg_dir, "*_seg.npy")))
    segs_b2nd = sorted(glob.glob(os.path.join(cfg_dir, "*_seg.b2nd")))
    by_case = {}
    for p in npzs:
        by_case[os.path.basename(p)[:-4]] = p
    for p in segs_b2nd:
        by_case.setdefault(os.path.basename(p)[:-9], p)
    n_npy_only = 0
    for p in segs_npy:
        c = os.path.basename(p)[:-8]
        if c not in by_case:
            by_case[c] = p
            n_npy_only += 1
    if not by_case:
        listing = sorted(os.listdir(cfg_dir))[:10] if os.path.isdir(cfg_dir) else "(目录不存在)"
        raise SystemExit(f"未找到 npz / *_seg.npy / *_seg.b2nd: {cfg_dir}; 目录内容前10项: {listing}")
    todo = sorted(by_case.values())
    layout = ("npz" if npzs else "") + \
             ("+b2nd" if (segs_b2nd and npzs) else ("b2nd" if segs_b2nd and not npzs else "")) + \
             ("+npy-only" if n_npy_only else "")
    if args.dry_run:
        todo = todo[: args.dry_run]
    print(f"[attr] {len(todo)} 例 | 布局={layout or 'mixed'} | dry_run={bool(args.dry_run)} | "
          f"workers={args.workers} | 阈值 thin<{args.thin_mm} med<{args.med_mm}", flush=True)
    if segs_b2nd and blosc2 is None:
        raise SystemExit("检测到 Blosc2 布局但未安装 blosc2: pip install blosc2")

    # spacing / patch_size 从 nnUNetPlans.json 读 (configuration 级, 全 case 共享)
    plans_path = os.path.join(args.preprocessed, "nnUNetPlans.json")
    with open(plans_path, encoding="utf-8") as f:
        plans = json.load(f)
    cfgp = plans["configurations"][args.config]
    spacing, patch = tuple(cfgp["spacing"]), tuple(cfgp["patch_size"])
    g_patch_size = patch
    print(f"[attr] spacing={spacing} patch={patch} (nnUNetPlans.json)", flush=True)

    if args.uninject:
        t0 = time.time()
        n_ok = 0
        if args.workers > 1:
            with Pool(args.workers) as pool:
                for msg in pool.imap_unordered(_uninject_one, todo):
                    n_ok += int(msg.startswith("[ok]"))
                    print(msg, flush=True)
        else:
            for p in todo:
                msg = _uninject_one(p)
                n_ok += int(msg.startswith("[ok]"))
                print(msg, flush=True)
        print(f"\nuninject 完成: {n_ok}/{len(todo)} 例恢复单通道, 用时 {(time.time()-t0)/60:.1f} min"
              f"\n数据集已回到原始状态, 任何 trainer 均可正常训练。", flush=True)
        return

    tasks = [(p, spacing, args.thin_mm, args.med_mm, bool(args.dry_run)) for p in todo]
    results, errors = [], []
    t0 = time.time()
    if args.workers > 1:
        with Pool(args.workers) as pool:
            for i, (case, counts, msg) in enumerate(pool.imap_unordered(process_case, tasks)):
                (errors if counts is None else results).append((case, counts, msg))
                _progress(i + 1, len(todo), case, counts, msg, errors)
    else:
        for i, t in enumerate(tasks):
            case, counts, msg = process_case(t)
            (errors if counts is None else results).append((case, counts, msg))
            _progress(i + 1, len(todo), case, counts, msg, errors)

    if errors:
        print(f"\n[ABORT] {len(errors)} 例失败, 逐条:", flush=True)
        for case, _, msg in errors[:20]:
            print(f"  {case}: {msg}", flush=True)
        sys.exit(1)

    # QC CSV 写到 --preprocessed 根目录 (配置目录内出现新后缀会让 infer_dataset_class 断言失败)
    out_csv = os.path.join(args.preprocessed, "attr_qc_per_case.csv")
    with open(out_csv, "w", newline="", encoding="utf-8") as f:
        cols = ["case", "spacing_xyz", "fg", "n_skel", "thin", "med", "thick", "wrote"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for _, c, _ in results:
            w.writerow(c)

    F = sum(c["fg"] for _, c, _ in results)
    thin = sum(c["thin"] for _, c, _ in results)
    med = sum(c["med"] for _, c, _ in results)
    thick = sum(c["thick"] for _, c, _ in results)
    print(f"\n==================== 归因图 QC 汇总 ({len(results)} 例, 用时 {(time.time()-t0)/60:.1f} min) ====================")
    print(f"前景 {F} | thin {thin} ({100*thin/F:.1f}%) | med {med} ({100*med/F:.1f}%) | "
          f"thick {thick} ({100*thick/F:.1f}%)")
    print(f"写入: {sum(c['wrote'] for _, c, _ in results)} 例" + (" (dry-run 未写)" if args.dry_run else ""))
    print(f"逐例 CSV: {out_csv}\n完成。可将本汇总与 CSV 发回留档。", flush=True)


def _progress(done, total, case, counts, msg, errors):
    tag = "ERR" if counts is None else "ok"
    extra = "" if counts is None else \
        f" fg={counts['fg']} thin={counts['thin']} med={counts['med']} thick={counts['thick']}"
    print(f"[{done}/{total}] {tag} {case} {msg}{extra}", flush=True)


if __name__ == "__main__":
    main()
