"""检验“某一帧的偏差方向是否和其他帧一致”。

背景
----
把生成视频第 q 帧的特征记为 Ge_q，真实视频第 q 帧的对应特征记为 Gt_q，两者之差
Ge_q − Gt_q 称为第 q 帧的偏差向量。本脚本对指定的某一帧 p，计算

    cos(Ge_p − Gt_p,  Ge_q − Gt_q)    对所有 q = 0, 1, ..., 总帧数 − 1

也就是第 p 帧的偏差方向与其余每一帧的偏差方向之间的余弦，用来回答“中间某一帧的差距
方向是不是和其他帧一致”。余弦接近 1 表示方向相同，接近 0 表示无关，负值表示相反。

特征来自哪里
------------
直接读取 extract_backtrack_features.py 的输出目录（每个 clip 一个文件夹），不重新运行模型。
如果提取时指定了 --rect，这里读到的就是遮蔽后保留下来的 patch / latent 位置，
被遮蔽的区域不会参与计算。

可选的特征空间（--space）：
    dino_flat   每帧的全部 DINOv2 patch 特征直接拼成一个长向量（默认）
    dino_mean   每帧的 DINOv2 patch 特征平均成一个向量
    dino_patch  逐 patch 计算余弦，再对所有 patch 取中位数
    latent      每帧的 latent 直接拉平成一个长向量（latent 在时间上压缩了 4 倍，
                所以横轴是 latent 帧的编号，不是像素帧编号）

两种归一化顺序（与 scatter 图的左右两列对应）：
    默认        先把 Ge_q、Gt_q 各自归一化成单位向量，再相减：a_q = u(Ge_q) − u(Gt_q)
    --raw       直接相减：a_q = Ge_q − Gt_q
两种口径下，计算余弦时每个偏差向量都会再各自归一化，所以结果不受偏差向量模长的影响。

用法：
    $V/python tools/drift_direction_consistency.py --features-root /workspace/solarwm-features/backtrack-237-masked
    $V/python tools/drift_direction_consistency.py --features-root <特征目录> --frames 60 --space dino_patch
    $V/python tools/drift_direction_consistency.py --features-root <特征目录> --frames 0 40 80 110 --raw

参数：
    --frames p1 p2 ...   要检验的帧编号（像素帧编号，从 0 开始）。默认取正向段里均匀分布的
                         三帧（正向段长度的 25%、50%、75% 处）。
    --space              特征空间，见上文。
    --raw                直接相减（不先归一化）。
    --top 10             在终端打印与第 p 帧方向最一致的 10 帧（--top 0 表示不打印）。
    --out-dir            输出目录，默认 <features-root>/plots/drift_direction

输出（每个 clip 一个子文件夹）：
    cos_row_<p:006d>.png    第 p 帧与其余所有帧的余弦随 q 的变化
    cos_rows.csv            被检验的每个帧 p 对应的余弦（每个 p 一列，每行一个 q）
    deviation_cosine.npy    所有帧两两之间的余弦矩阵 [总帧数, 总帧数]（dino_patch 空间
                            只计算被检验的帧所在的行，不保存这个文件）
    summary.txt             每个被检验的帧 p 的统计摘要
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

try:
    import matplotlib
except ImportError:  # 没装 matplotlib 时仍然会写出全部数值结果，只是不画图
    matplotlib = None
else:
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

BLOCK = 16          # 分块处理时每块的帧数，控制内存占用
SMOOTH = 25         # 折线的滑动平均窗口（帧数）
EPS = 1e-8         # 归一化时防止除零
SPACES = ("dino_flat", "dino_mean", "dino_patch", "latent")


# --------------------------------------------------------------------------- 基础工具
def unit_last(array):
    """把数组最后一维上的每个向量归一化成单位向量（其余维度不变）。"""
    return array / np.maximum(np.linalg.norm(array, axis=-1, keepdims=True), EPS)


def unit_rows(matrix):
    """把矩阵的每一行归一化成单位向量。"""
    return unit_last(matrix)


def moving_average(values, window=SMOOTH):
    """滑动平均：每个点取它自己和左右各 window//2 个点的平均，两端不足时用现有的点。"""
    half = window // 2
    padded = np.pad(values, (half, half), mode="edge")
    kernel = np.ones(window, dtype=np.float64) / window
    return np.convolve(padded, kernel, mode="valid")


def load_clip(clip_dir: Path, space: str):
    """读取一个 clip 的生成特征和真实特征，返回 (meta, generated, gt)。"""
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    name = "latent" if space == "latent" else "dino_patch"
    generated = np.load(clip_dir / f"generated_{name}.npy", mmap_mode="r")
    gt = np.load(clip_dir / f"gt_{name}.npy", mmap_mode="r")
    return meta, generated, gt


# --------------------------------------------------------------------------- 偏差向量与余弦
def flat_deviations(generated, gt, space, raw):
    """dino_flat / dino_mean / latent 空间：返回每一帧的偏差向量 [帧数, 维度]，float16。

    第 q 行是 Ge_q − Gt_q（--raw），或 u(Ge_q) − u(Gt_q)（默认）。
    分块处理，任何时刻只在内存中保留 BLOCK 帧的 float32 数据。
    结果存成 float16 是为了节省内存（余弦对精度不敏感，后续计算时会转回 float32）。
    """
    if space == "latent":
        # latent 的形状是 [latent 帧数, 通道, 位置]，把通道和位置拼在一起作为一帧的特征
        left = np.asarray(generated.reshape(generated.shape[0], -1), dtype=np.float32)
        right = np.asarray(gt.reshape(gt.shape[0], -1), dtype=np.float32)
        if not raw:
            left, right = unit_rows(left), unit_rows(right)
        # latent 只有几十帧，直接用 float32 保存以保证精度
        return left - right

    chunks = []
    total = generated.shape[0]
    for start in range(0, total, BLOCK):
        left = np.asarray(generated[start : start + BLOCK], dtype=np.float32)   # [b, K, 768]
        right = np.asarray(gt[start : start + BLOCK], dtype=np.float32)
        if space == "dino_mean":   # [b, K, 768] -> [b, 768]：只在保留下来的 patch 上平均
            left, right = left.mean(axis=1), right.mean(axis=1)
        if not raw:                 # dino_flat：对每个 patch 单独归一化；dino_mean：对平均后的向量归一化
            left, right = unit_last(left), unit_last(right)
        # dino_flat 的偏差向量很长（每帧上百万维），存成 float16 节省内存（余弦对精度不敏感，
        # 后续计算时会转回 float32）；dino_mean 每帧只有一个 768 维向量，保持 float32。
        chunk = left - right
        chunks.append(chunk.reshape(len(chunk), -1).astype(np.float16 if space == "dino_flat" else np.float32))
    return np.concatenate(chunks, axis=0)


def gram_matrix(deviations):
    """所有帧两两之间的余弦矩阵 [帧数, 帧数]。分块计算，控制内存。"""
    total = deviations.shape[0]
    result = np.empty((total, total), dtype=np.float32)
    for i in range(0, total, BLOCK):
        left = unit_rows(np.asarray(deviations[i : i + BLOCK], dtype=np.float32))
        for j in range(0, total, BLOCK):
            right = unit_rows(np.asarray(deviations[j : j + BLOCK], dtype=np.float32))
            result[i : i + left.shape[0], j : j + right.shape[0]] = left @ right.T
    return result


def patch_cosine_rows(generated, gt, raw, frame_list):
    """dino_patch 空间：只计算被检验的帧 p 所在的行。

    返回 [len(frame_list), 帧数]：第 (i, q) 个元素是第 p_i 帧和第 q 帧的偏差向量逐 patch
    求余弦后，对所有 patch 取的中位数。
    """
    total = generated.shape[0]
    result = np.empty((len(frame_list), total), dtype=np.float32)
    # 先把被检验的帧的偏差向量取出来，逐 patch 归一化：[len(frame_list), K, 768]
    anchors = []
    for frame in frame_list:
        left = np.asarray(generated[frame], dtype=np.float32)
        right = np.asarray(gt[frame], dtype=np.float32)
        if not raw:
            left, right = unit_last(left), unit_last(right)
        anchors.append(unit_last(left - right))
    anchors = np.stack(anchors)
    for start in range(0, total, BLOCK):
        left = np.asarray(generated[start : start + BLOCK], dtype=np.float32)   # [b, K, 768]
        right = np.asarray(gt[start : start + BLOCK], dtype=np.float32)
        if not raw:
            left, right = unit_last(left), unit_last(right)
        block = unit_last(left - right)                                           # [b, K, 768]
        # [len(frame_list), K] x [b, K, 768] -> [len(frame_list), b, K]，再对 K 取中位数
        cosine = np.einsum("pkd,bkd->pbk", anchors, block)
        result[:, start : start + len(block)] = np.median(cosine, axis=2)
    return result


# --------------------------------------------------------------------------- 画图与输出
def plot_row(path, frame, values, smooth, turn, space, raw):
    """第 frame 帧与其余所有帧的余弦。"""
    total = len(values)
    x = np.arange(total)
    fig, axis = plt.subplots(figsize=(12, 5))
    axis.axhline(0.0, color="#999999", lw=0.8)
    if turn < total:
        axis.axvline(turn - 0.5, color="#666666", lw=1.0, ls="--")
        axis.text(turn - 0.5, axis.get_ylim()[1], " turn", va="top", fontsize=9, color="#666666")
    axis.scatter(x, values, s=5, color="#2f7fbf", alpha=0.45, label="cos(dev_p, dev_q)")
    axis.plot(x, moving_average(values), color="#d62728", lw=2.0, label=f"moving average ({smooth})")
    axis.axvline(frame, color="#9467bd", lw=1.2, ls=":")
    axis.scatter([frame], [values[frame]], s=60, color="#9467bd", zorder=5)
    axis.set_xlabel("q (frame index%s)" % (", latent frames" if space == "latent" else ""))
    axis.set_ylabel("cos(Ge_p − Gt_p, Ge_q − Gt_q)")
    axis.set_title(f"frame p = {frame}, space = {space}%s" % (", raw" if raw else ""), fontsize=11)
    axis.set_ylim(-1.0, 1.0)
    axis.legend(loc="upper right", fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def summarize(frame, values, turn, top):
    """第 frame 帧的余弦统计，返回文本行列表。"""
    others = np.ones(len(values), dtype=bool)
    others[frame] = False
    before = values[:frame]
    after = values[frame + 1 :]
    lines = [
        f"frame p = {frame}",
        f"  与其他所有帧的平均余弦      {values[others].mean():+.3f}",
        f"  与之前的帧的平均余弦        {before.mean():+.3f}" if len(before) else "  （没有之前的帧）",
        f"  与之后的帧的平均余弦        {after.mean():+.3f}" if len(after) else "  （没有之后的帧）",
        f"  余弦 > 0.5 的帧数           {int((values[others] > 0.5).sum())} / {int(others.sum())}",
        f"  余弦 < 0 的帧数              {int((values[others] < 0).sum())} / {int(others.sum())}",
    ]
    if top:
        order = np.argsort(-np.where(others, values, -np.inf))[:top]
        lines.append("  方向最一致的帧（q, 余弦）：" + ", ".join(f"({int(q)}, {values[q]:+.3f})" for q in order))
    return lines


def main():
    parser = argparse.ArgumentParser(description="某一帧的偏差方向与其余所有帧的一致性")
    parser.add_argument("--features-root", required=True, type=Path, help="extract_backtrack_features.py 的输出目录")
    parser.add_argument("--frames", type=int, nargs="*", default=None, help="要检验的帧编号（像素帧）")
    parser.add_argument("--space", choices=SPACES, default="dino_flat")
    parser.add_argument("--raw", action="store_true", help="直接相减，不先归一化")
    parser.add_argument("--top", type=int, default=10, help="打印方向最一致的多少帧（0 表示不打印）")
    parser.add_argument("--out-dir", type=Path, default=None, help="默认 <features-root>/plots/drift_direction")
    args = parser.parse_args()

    out_root = args.out_dir or args.features_root / "plots" / "drift_direction"
    for clip_dir in sorted(path for path in args.features_root.iterdir() if (path / "meta.json").is_file()):
        meta, generated, gt = load_clip(clip_dir, args.space)
        frames, turn = int(meta["frames"]), int(meta["turn"])
        count = generated.shape[0]          # 当前空间的帧数（latent 空间下小于像素帧数）
        # 默认取正向段里均匀分布的三帧；同时保证不超过当前空间的帧数
        frame_list = args.frames if args.frames else [int(round(turn * part)) for part in (0.25, 0.5, 0.75)]
        frame_list = sorted({min(max(int(frame), 0), count - 1) for frame in frame_list})
        print(f"== {clip_dir.name}  空间 {args.space}{' (raw)' if args.raw else ''}  当前空间帧数 {count}")
        if args.space == "dino_patch":
            rows = patch_cosine_rows(generated, gt, args.raw, frame_list)
        else:
            matrix = gram_matrix(flat_deviations(generated, gt, args.space, args.raw))
            rows = matrix[frame_list]
        target = out_root / clip_dir.name
        target.mkdir(parents=True, exist_ok=True)
        np.savetxt(target / "cos_rows.csv", rows.T, delimiter=",",
                   header=",".join(f"p_{frame}" for frame in frame_list), comments="")
        if args.space != "dino_patch":
            np.save(target / "deviation_cosine.npy", matrix)
        lines = []
        for index, frame in enumerate(frame_list):
            rows[index, frame] = 1.0      # 与自身的余弦恒为 1（数值上可能有微小误差）
            lines.extend(summarize(frame, rows[index], turn, args.top))
            lines.append("")
            if matplotlib is not None:
                plot_row(target / f"cos_row_{frame:06d}.png", frame, rows[index], SMOOTH,
                         turn if args.space != "latent" else (turn + 3) // 4, args.space, args.raw)
        (target / "summary.txt").write_text("\n".join(lines), encoding="utf-8")
        print("\n".join(lines))
        print(f"结果已写入 {target}\n")


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
