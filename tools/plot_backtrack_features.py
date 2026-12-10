# -*- coding: utf-8 -*-
"""把每一对"同位姿帧"的数值逐对画成散点图（不截尾、不汇总），数据来自
extract_backtrack_features.py 的输出，分析口径与 analyze_backtrack_features.py 相同。

对每一对 (t, j)：
  F  = 生成视频正向段第 t 帧
  B  = 生成视频回退段第 j 帧（与 F 同一相机位姿，t = 2*turn-2-j）
  Gt = 真实视频第 t 帧（与 F 同一时刻、同一位姿）
  Gb = 真实视频第 j 帧（与 B 同一时刻，但真实相机的位姿不同；只用作"自然变化"基线）

每个 (clip, 特征空间) 输出一张图（3 行 2 列）和一份逐对数值 CSV：
  第 1 行  方向余弦（逐对散点 + 滑动平均趋势线）
            左：先归一化再相减   a = F/|F| - Gt/|Gt|,  b = B/|B| - Gt/|Gt|,  d = B/|B| - F/|F|
            右：直接相减         a = F - Gt,           b = B - Gt,           d = B - F
          两条余弦本身都会再除以模长，所以画的是"方向"；两种口径的区别只在差向量怎么取。
            cos(B-F, F-Gt)  回退帧是否沿正向偏差的方向继续偏离真实
            cos(B-F, B-Gt)  同上，以回退帧自身的偏差为参照
            cos(F-Gt, B-Gt) 正向偏差与回退偏差是否同向
  第 2 行  模长 |a| |b| |d|（左：归一化口径；右：直接相减口径，量纲不同，只看相对关系）
  第 3 行  距离 gap = dist(B,F)、自然变化基线 baseline = dist(Gb,Gt)、excess = gap - baseline

横轴是回退距离（回退帧离折返点多少个像素帧）；折返点附近 d 接近 0，方向余弦噪声很大。

另外输出一张汇总图（DINO 整帧特征，所有 clip 叠加）。图中文字用英文，因为服务器一般没有中文字体。

用法:
  $V/python tools/plot_backtrack_features.py --features-root /workspace/solarwm-features/backtrack-597
没有 matplotlib 时仍然会写出全部 CSV，并提示安装命令：
  uv pip install --python $V/python matplotlib
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # 不显示窗口，只写文件
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

# 复用分析脚本里的工具函数和配对逻辑，保证两边的口径完全一致
from analyze_backtrack_features import cosine_rows, distance, latent_pairs, pixel_pairs, unit

WINDOW = 25  # 滑动平均的窗口（按配对数计，约 ±12 对）
COS_LABELS = (  # (列名, 图例, 颜色)
    ("cos_da", "cos(B-F, F-Gt)", "tab:blue"),
    ("cos_db", "cos(B-F, B-Gt)", "tab:orange"),
    ("cos_ab", "cos(F-Gt, B-Gt)", "tab:green"),
)
NORM_LABELS = (
    ("norm_a", "|F-Gt|", "tab:green"),
    ("norm_b", "|B-Gt|", "tab:red"),
    ("norm_d", "|B-F|", "tab:purple"),
)
DIST_LABELS = (
    ("gap", "gap = dist(B,F)", "tab:purple"),
    ("baseline", "baseline = dist(Gb,Gt)", "tab:gray"),
    ("excess", "excess = gap - baseline", "tab:brown"),
)


# --------------------------------------------------------------------------- 逐对计算
def moving_average(values, window=WINDOW):
    """以每个点为中心、左右各约 window//2 个点取平均（边缘处窗口自动缩小）。"""
    values = np.asarray(values, dtype=np.float64)
    half = max(1, window // 2)
    out = np.empty_like(values)
    for index in range(len(values)):
        low, high = max(0, index - half), min(len(values), index + half + 1)
        out[index] = values[low:high].mean()
    return out


def _unit_rows(x):
    """[N, ...] -> [N, D]，整帧展平后归一化到单位长度。"""
    return unit(x)


def _flat(x):
    return np.asarray(x, dtype=np.float32).reshape(len(x), -1)


def per_pair(B, F, Gt, Gb):
    """对一组配对的特征计算全部逐对指标，返回列名 -> 一维数组的字典。

    B、F、Gt、Gb 形状相同 [N, ...]，按回退距离由近到远排列。
    距离类指标：二维输入算整帧余弦；三维输入（dino_grid）逐位置算余弦再平均。
    方向类指标：一律把整帧特征展平成一个向量再算（见模块说明）。
    """
    f_unit, b_unit, g_unit = _unit_rows(F), _unit_rows(B), _unit_rows(Gt)
    a_vec = f_unit - g_unit  # 归一化口径：正向偏差
    b_vec = b_unit - g_unit  # 归一化口径：回退帧相对真实的偏差
    d_vec = b_unit - f_unit  # 归一化口径：偏差向量

    f_raw, b_raw, g_raw = _flat(F), _flat(B), _flat(Gt)
    a_raw, b_raw, d_raw = f_raw - g_raw, b_raw - g_raw, b_raw - f_raw

    gap = distance(B, F)
    baseline = distance(Gb, Gt)
    return {
        "cos_da": cosine_rows(d_vec, a_vec),
        "cos_db": cosine_rows(d_vec, b_vec),
        "cos_ab": cosine_rows(a_vec, b_vec),
        "norm_a": np.linalg.norm(a_vec, axis=1),
        "norm_b": np.linalg.norm(b_vec, axis=1),
        "norm_d": np.linalg.norm(d_vec, axis=1),
        "cos_da_raw": cosine_rows(d_raw, a_raw),
        "cos_db_raw": cosine_rows(d_raw, b_raw),
        "cos_ab_raw": cosine_rows(a_raw, b_raw),
        "norm_a_raw": np.linalg.norm(a_raw, axis=1),
        "norm_b_raw": np.linalg.norm(b_raw, axis=1),
        "norm_d_raw": np.linalg.norm(d_raw, axis=1),
        "gap": gap,
        "baseline": baseline,
        "excess": gap - baseline,
        "e_f": distance(F, Gt),
        "e_b": distance(B, Gt),
    }


def load_spaces(clip_dir: Path):
    """读取一个 clip 的特征，返回 (meta, [(空间名, 横轴数组, 指标字典), ...])。

    横轴是"回退距离"（像素帧）：回退帧离折返点多少帧。latent 帧用它的锚点像素帧位姿换算。
    """
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    frames, turn = int(meta["frames"]), int(meta["turn"])

    def load(name):
        path = clip_dir / f"{name}.npy"
        return np.load(path).astype(np.float32) if path.is_file() else None

    generated_latent, gt_latent = load("generated_latent"), load("gt_latent")
    generated_mean, gt_mean = load("generated_dino_mean"), load("gt_dino_mean")
    generated_grid, gt_grid = load("generated_dino_grid"), load("gt_dino_grid")

    spaces = []
    if generated_latent is not None and gt_latent is not None:
        pairs = latent_pairs(frames, turn)
        if pairs:
            k_forward, k_backtrack = (np.asarray(values) for values in zip(*pairs))
            pose_back = 4 * k_backtrack - 3  # 回退 latent 帧的锚点像素帧
            pose_forward = 4 * k_forward - 3
            spaces.append((
                "latent",
                pose_back - turn,
                pose_forward,
                per_pair(generated_latent[k_backtrack], generated_latent[k_forward],
                         gt_latent[k_forward], gt_latent[k_backtrack]),
            ))
    for name, generated, gt in (("dino_mean", generated_mean, gt_mean), ("dino_grid", generated_grid, gt_grid)):
        if generated is None or gt is None:
            continue
        t_index, j_index = (np.asarray(values) for values in zip(*pixel_pairs(frames, turn)))
        spaces.append((
            name,
            j_index - turn,
            t_index,
            per_pair(generated[j_index], generated[t_index], gt[t_index], gt[j_index]),
        ))
    return meta, spaces


# --------------------------------------------------------------------------- 画图
def scatter_panel(ax, x, metrics, labels, title, ylabel):
    """在一个坐标轴上画若干条逐对散点及其滑动平均趋势线。"""
    for key, legend, color in labels:
        values = metrics[key]
        ax.scatter(x, values, s=7, alpha=0.3, color=color, edgecolors="none")
        ax.plot(x, moving_average(values), color=color, linewidth=1.8, label=legend)
    ax.axhline(0.0, color="black", linewidth=0.8)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("backtrack distance (pixel frames)")
    ax.set_ylabel(ylabel)
    ax.grid(alpha=0.25)


def plot_clip_space(out_png: Path, title: str, x, metrics):
    fig = plt.figure(figsize=(15, 11))
    grid = fig.add_gridspec(3, 2)
    top_left = fig.add_subplot(grid[0, 0])
    fig.suptitle(title, fontsize=12)
    scatter_panel(top_left, x, metrics, COS_LABELS, "direction cosines: normalize then subtract", "cosine")
    scatter_panel(fig.add_subplot(grid[0, 1]), x, metrics,
                   tuple((key + "_raw", legend, color) for key, legend, color in COS_LABELS),
                   "direction cosines: raw subtract", "cosine")
    scatter_panel(fig.add_subplot(grid[1, 0]), x, metrics, NORM_LABELS,
                   "deviation sizes: normalize then subtract", "norm")
    scatter_panel(fig.add_subplot(grid[1, 1]), x, metrics,
                   tuple((key + "_raw", legend, color) for key, legend, color in NORM_LABELS),
                   "deviation sizes: raw subtract", "norm (raw units)")
    bottom = fig.add_subplot(grid[2, :])  # 第 3 行整行
    scatter_panel(bottom, x, metrics, DIST_LABELS,
                  "same-pose distance vs natural-change baseline", "1 - cosine")
    handles, legends = top_left.get_legend_handles_labels()
    fig.legend(handles, legends, loc="upper right", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


def plot_summary(out_png: Path, collected):
    """所有 clip 叠加：DINO 整帧特征上的三个方向余弦（归一化口径）。"""
    fig, axes = plt.subplots(1, 3, figsize=(16, 4.6), sharey=True)
    for axis, (key, legend, _) in zip(axes, COS_LABELS):
        for index, (clip_id, x, metrics) in enumerate(collected):
            color = f"C{index}"
            axis.scatter(x, metrics[key], s=7, alpha=0.25, color=color, edgecolors="none")
            axis.plot(x, moving_average(metrics[key]), color=color, linewidth=1.8, label=clip_id[:8])
        axis.axhline(0.0, color="black", linewidth=0.8)
        axis.set_title(legend, fontsize=10)
        axis.set_xlabel("backtrack distance (pixel frames)")
        axis.grid(alpha=0.25)
    axes[0].set_ylabel("cosine")
    axes[0].legend(fontsize=8)
    fig.suptitle("DINO mean-pooled features, all clips (normalize then subtract)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(out_png, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- 主流程
def write_csv(path: Path, x, pose_forward, metrics):
    """逐对数值写成 CSV：t = 正向帧（锚点像素帧），j = 回退帧（锚点像素帧）。"""
    columns = ["t_forward", "j_backtrack", "backtrack_distance", *metrics.keys()]
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(columns)
        for index in range(len(x)):
            t = int(pose_forward[index])
            distance_frames = int(x[index])
            # 同位姿条件 t = 2*turn-2-j，而回退距离 = j-turn，两式相减得 j = t + 2*回退距离 + 2
            j = t + 2 * distance_frames + 2
            row = [t, j, distance_frames]
            writer.writerow(row + [f"{float(metrics[key][index]):.6f}" for key in metrics])


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--features-root", required=True, type=Path,
                        help="extract_backtrack_features.py 的输出目录")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录，默认 <features-root>/plots")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.features_root / "plots")
    csv_dir, fig_dir = out_dir / "csv", out_dir / "fig"
    csv_dir.mkdir(parents=True, exist_ok=True)

    clip_dirs = sorted(path for path in args.features_root.iterdir() if (path / "meta.json").is_file())
    if not clip_dirs:
        raise SystemExit(f"没有找到任何 clip 文件夹: {args.features_root}")

    summary = []
    for clip_dir in clip_dirs:
        meta, spaces = load_spaces(clip_dir)
        for name, x, pose_forward, metrics in spaces:
            csv_path = csv_dir / f"{clip_dir.name}_{name}.csv"
            write_csv(csv_path, x, pose_forward, metrics)
            print(f"  CSV  {csv_path}")
            if name == "dino_mean":
                summary.append((meta["clip_id"], x, metrics))
            if HAVE_MPL:
                fig_dir.mkdir(parents=True, exist_ok=True)
                fig_path = fig_dir / f"{clip_dir.name}_{name}.png"
                plot_clip_space(fig_path, f"{meta['slot']}  clip {meta['clip_id']}  [{name}]", x, metrics)
                print(f"  图   {fig_path}")
    if HAVE_MPL and summary:
        fig_dir.mkdir(parents=True, exist_ok=True)
        path = fig_dir / "summary_dino_mean.png"
        plot_summary(path, summary)
        print(f"  图   {path}")
    if not HAVE_MPL:
        print("没有安装 matplotlib，只写出了 CSV。安装后重新运行即可出图：")
        print("  uv pip install --python $V/python matplotlib")


if __name__ == "__main__":
    main()
