# -*- coding: utf-8 -*-
"""对"先正向、后原路回退"实验的特征做完整的比较和画图。

只依赖 numpy（画图需要 matplotlib），不需要显卡和模型。数据来自 extract_backtrack_features.py
保存的原始特征（每个 clip 一个文件夹）：
  *_dino_patch.npy  [597, 1705, 768]  DINOv2 完整 patch token（未做任何池化）
  *_latent.npy      [150, 48, 30, 54] Wan VAE latent
  *_thumbs.npy      [597, 240, 432, 3] 缩略图（只用于画热力图的底图）

实验设置：generated 共 N 帧，前 turn 帧沿原始相机正向，之后相机原路回退。回退段第 j 帧与
正向段第 t = 2*turn-2-j 帧处在同一个相机位姿。每一对同位姿帧取四个特征：
  F  = 生成视频正向帧 t          Gt = 真实视频第 t 帧（与 F 同一时刻、同一位姿）
  B  = 生成视频回退帧 j          Gb = 真实视频第 j 帧（只用作"自然变化"基线，不是 B 的真值）

本脚本把所有比较方式放在一起，分三个层次（由粗到细）。每个层次的方向指标都给出两种口径：
"先归一化再相减"（F、B、Gt 先各自变成单位向量）和"先相减再归一化"（直接相减，算余弦时再归一化，
列名带后缀 _raw）。

  层次 1  整帧 / 池化空间。计算和文本汇总在 analyze_backtrack_features.py 里，本脚本负责
          逐对散点图（scatter_<空间>.png）：
            latent_global  整个 latent 帧展平成一个向量
            latent_local   latent 的每个空间位置单独算，再对位置取平均
            dino_mean      1705 个 patch token 平均成一个整帧向量（由 patch token 现算）
            dino_grid      patch 网格平均池化成 4x7 个区域，每个区域单独算（由 patch token 现算）
  层次 2  整帧展平、不池化：1705x768 直接展平成一个 130 万维向量再比较（flat_* 指标）。
          展平后的余弦等价于"逐 patch 余弦按两个 patch 模长的乘积加权"，模长大的 patch 权重更大。
  层次 3  逐 patch：1705 个位置各自比较，得到"画面上每个位置相差多少"的分布图。
            sim_BF    cos(B_p, F_p)    同位姿的回退帧与正向帧在该位置的相似度（核心量）
            sim_FGt   cos(F_p, Gt_p)   正向帧自身的误差
            sim_BGt   cos(B_p, Gt_p)   回退帧相对"正向时刻真实帧"的差异（含时间流逝带来的变化）
            sim_GbGt  cos(Gb_p, Gt_p)  真实视频两个时刻之间的自然变化（基线）
            cos_da    cos(d_p, a_p)    回退帧是否沿正向偏差方向继续远离真实（接近 1 才支持）
            cos_db    cos(d_p, b_p)    同上，以回退帧自身的偏差为参照
            cos_ab    cos(a_p, b_p)    正向偏差与回退偏差是否同向
          其中 a_p = F_p - Gt_p，b_p = B_p - Gt_p，d_p = B_p - F_p，恒有 d_p = b_p - a_p。
          下标 p 表示"在第 p 个 patch 上"。折返点附近 d_p 接近 0，方向余弦噪声很大。

距离统一用 1 - 余弦（0 相同，2 相反）。

输出（默认写到 <features-root>/plots/）：
  <clip>/curves.png          3 行 x 2 列，横轴都是回退距离：逐 patch 距离分布 / 超阈值占比 /
                             与真实帧的距离 / 逐 patch 方向余弦 / 整帧展平距离 / 整帧展平方向余弦
  <clip>/pair_XXXXXX.png     选定帧的叠加热力图：上排 F / B / Gt 画面，下排三张差异叠在 B 画面上
  <clip>/scatter_<空间>.png  整帧 / 池化空间的逐对散点图（每个点是一对帧，不截尾、不汇总）；
                             其中 scatter_dino_flat.png 是整帧展平、不池化的 DINOv2 特征
  <clip>/pairs.csv           每对帧一行的全部数值（逐 patch 统计量 + 整帧展平指标）
  <clip>/patch_metrics.npz   逐 patch 的 [297, 1705] 矩阵，想换阈值或统计方式时不用重算
  <clip>/flat_metrics.npz    整帧展平的 [297] 指标
  summary_curves.png         所有 clip 叠加的逐 patch 距离中位数和超阈值占比

同时把 analyze_backtrack_features.py 的文本汇总打印到屏幕。图中文字用英文（服务器一般没有中文字体）。

注意：
  * 逐 patch 余弦的绝对值意义不大（DINOv2 的 patch 之间有较高的基础相似度），要看相对关系：
    与基线比、与不同回退距离比、以及空间分布。
  * 画面中运动的人物没有被排除，人物所在位置会一直显示为差异。
  * --threshold 只影响"超阈值占比"这一个统计量，其余不依赖它。

用法:
  $V/python tools/compare_patch_features.py --features-root /workspace/solarwm-features/backtrack-597
没有 matplotlib 时仍然会写出全部 .npz 和 CSV，并提示安装命令：
  uv pip install --python $V/python matplotlib
"""
import argparse
import csv
from pathlib import Path

import numpy as np

try:
    import matplotlib

    matplotlib.use("Agg")  # 不显示窗口，只写文件
    import matplotlib.pyplot as plt

    HAVE_MPL = True
except ImportError:
    HAVE_MPL = False

# 复用分析脚本里的读取、配对、指标计算和文本汇总，保证所有脚本口径一致
from analyze_backtrack_features import COS_NAMES, analyze_clip, load_clip, patch_metrics, pixel_pairs

WINDOW = 25  # 滑动平均的窗口（按配对数计，约 ±12 对），用作散点图上的趋势线
# 散点图的三组曲线：(指标名, 图例, 颜色)
COS_LABELS = (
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


# --------------------------------------------------------------------------- 逐对数值
def moving_average(values, window=WINDOW):
    """以每个点为中心、左右各约 window//2 个点取平均（边缘处窗口自动缩小）。"""
    values = np.asarray(values, dtype=np.float64)
    half = max(1, window // 2)
    out = np.empty_like(values)
    for index in range(len(values)):
        low, high = max(0, index - half), min(len(values), index + half + 1)
        out[index] = values[low:high].mean()
    return out


def summarize(patch, flat, t_index, j_index, turn, threshold):
    """把逐 patch 矩阵和整帧展平指标整理成"每对帧一行"的字典列表（写成 pairs.csv）。

    patch：{名称: [配对数, 1705]}，flat：{名称: [配对数]}，都来自 analyze.patch_metrics。
    对相似度先换成距离（1 - 余弦）再统计：均值、中位数、10%/90% 分位数，以及距离超过
    threshold 的 patch 占比（"画面上有多少比例明显变了"）。
    对方向余弦统计均值和中位数。整帧展平的相似度同样换成距离，其余原样保留。
    """
    distance_bf = 1.0 - patch["sim_BF"]  # 同位姿差异
    distance_base = 1.0 - patch["sim_GbGt"]  # 自然变化基线
    distance_fg = 1.0 - patch["sim_FGt"]  # 正向帧自身的误差
    distance_bg = 1.0 - patch["sim_BGt"]  # 回退帧相对"正向时刻真实帧"的差异
    rows = []
    for index in range(len(t_index)):
        row = {
            "t_forward": int(t_index[index]),
            "j_backtrack": int(j_index[index]),
            "backtrack_distance": int(j_index[index]) - int(turn),
        }
        for prefix, matrix in (("bf", distance_bf), ("base", distance_base)):
            row[f"{prefix}_mean"] = float(matrix[index].mean())
            row[f"{prefix}_median"] = float(np.median(matrix[index]))
            row[f"{prefix}_p10"] = float(np.percentile(matrix[index], 10))
            row[f"{prefix}_p90"] = float(np.percentile(matrix[index], 90))
            row[f"{prefix}_frac"] = float((matrix[index] > threshold).mean())
        row["excess_frac"] = row["bf_frac"] - row["base_frac"]
        row["fg_median"] = float(np.median(distance_fg[index]))
        row["bg_median"] = float(np.median(distance_bg[index]))
        for name in (*COS_NAMES, *(value + "_raw" for value in COS_NAMES)):
            row[f"{name}_mean"] = float(patch[name][index].mean())
            row[f"{name}_median"] = float(np.median(patch[name][index]))
        for name, value in flat.items():
            row[name] = float(1.0 - value[index]) if name.startswith("flat_sim_") else float(value[index])
        rows.append(row)
    return rows


def write_csv(path, rows):
    """把 summarize 的结果写成 CSV，列顺序与字典键顺序一致。"""
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        for row in rows:
            writer.writerow({key: (f"{value:.6f}" if isinstance(value, float) else value) for key, value in row.items()})


# --------------------------------------------------------------------------- 画图：曲线
def _style(axis, ylabel):
    """统一的坐标轴样式：横轴是回退距离。"""
    axis.set_xlabel("backtrack distance (pixel frames)")
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)


def plot_curves(path, title, distance, rows):
    """每个 clip 一张图，3 行 x 2 列，横轴都是回退距离。rows 是 summarize 的输出。"""

    def column(key):
        return np.asarray([row[key] for row in rows])

    fig, axes = plt.subplots(3, 2, figsize=(15, 13))
    fig.suptitle(title, fontsize=12)

    # 第 1 行左：逐 patch 距离的分布（中位数 + 10%~90% 区间）对比自然变化基线
    axis = axes[0][0]
    axis.plot(distance, column("bf_median"), color="tab:purple", label="median dist(B,F)")
    axis.plot(distance, column("base_median"), color="tab:gray", linestyle="--", label="median baseline dist(Gb,Gt)")
    axis.fill_between(distance, column("bf_p10"), column("bf_p90"), color="tab:purple", alpha=0.15, label="B-F 10%-90%")
    axis.set_title("per-patch distance across the frame")
    axis.legend(fontsize=8)
    _style(axis, "1 - cosine")

    # 第 1 行右：距离超过阈值的 patch 占比
    axis = axes[0][1]
    axis.plot(distance, column("bf_frac"), color="tab:purple", label="dist(B,F) > threshold")
    axis.plot(distance, column("base_frac"), color="tab:gray", linestyle="--", label="baseline > threshold")
    axis.set_title("fraction of patches clearly different")
    axis.legend(fontsize=8)
    _style(axis, "fraction")

    # 第 2 行左：与"正向时刻真实帧"的距离
    axis = axes[1][0]
    axis.plot(distance, column("fg_median"), color="tab:green", label="median dist(F,Gt)  (forward error)")
    axis.plot(distance, column("bg_median"), color="tab:red", label="median dist(B,Gt)")
    axis.set_title("distance to the ground-truth frame of the forward pass")
    axis.legend(fontsize=8)
    _style(axis, "1 - cosine")

    # 第 2 行右：逐 patch 方向余弦的中位数（实线：先归一化再相减；虚线：先相减再归一化）
    axis = axes[1][1]
    for key, legend, color, style in (
        ("cos_da_median", "cos(B-F, F-Gt)", "tab:blue", "-"),
        ("cos_db_median", "cos(B-F, B-Gt)", "tab:orange", "-"),
        ("cos_ab_median", "cos(F-Gt, B-Gt)", "tab:green", "-"),
        ("cos_da_raw_median", "cos(B-F, F-Gt) raw", "tab:blue", "--"),
        ("cos_db_raw_median", "cos(B-F, B-Gt) raw", "tab:orange", "--"),
        ("cos_ab_raw_median", "cos(F-Gt, B-Gt) raw", "tab:green", "--"),
    ):
        axis.plot(distance, column(key), color=color, linestyle=style, label=legend)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title("per-patch direction cosines (median across patches)")
    axis.legend(fontsize=7, framealpha=1.0)
    _style(axis, "cosine")

    # 第 3 行左：整帧展平（不池化）的距离
    axis = axes[2][0]
    for key, legend, color, style in (
        ("flat_sim_BF", "dist(B,F)", "tab:purple", "-"),
        ("flat_sim_GbGt", "baseline dist(Gb,Gt)", "tab:gray", "--"),
        ("flat_sim_FGt", "dist(F,Gt)", "tab:green", "-"),
        ("flat_sim_BGt", "dist(B,Gt)", "tab:red", "-"),
    ):
        axis.plot(distance, column(key), color=color, linestyle=style, label=legend)
    axis.set_title("flattened whole-frame distance (1705x768, no pooling)")
    axis.legend(fontsize=8)
    _style(axis, "1 - cosine")

    # 第 3 行右：整帧展平的方向余弦（实线 / 虚线 对应两种口径）
    axis = axes[2][1]
    for key, legend, color, style in (
        ("flat_cos_da", "cos(B-F, F-Gt)", "tab:blue", "-"),
        ("flat_cos_db", "cos(B-F, B-Gt)", "tab:orange", "-"),
        ("flat_cos_ab", "cos(F-Gt, B-Gt)", "tab:green", "-"),
        ("flat_cos_da_raw", "cos(B-F, F-Gt) raw", "tab:blue", "--"),
        ("flat_cos_db_raw", "cos(B-F, B-Gt) raw", "tab:orange", "--"),
        ("flat_cos_ab_raw", "cos(F-Gt, B-Gt) raw", "tab:green", "--"),
    ):
        axis.plot(distance, column(key), color=color, linestyle=style, label=legend)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title("flattened direction cosines (solid: normalize first; dashed: raw)")
    axis.legend(fontsize=8, framealpha=1.0)
    _style(axis, "cosine")

    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


def plot_summary(path, collected, threshold):
    """所有 clip 叠加：逐 patch 距离的中位数和超阈值占比。collected 的元素是 (clip_id, 回退距离, rows)。"""
    fig, axes = plt.subplots(1, 2, figsize=(15, 4.8))
    for index, (clip_id, distance, rows) in enumerate(collected):
        color = f"C{index}"
        values = {key: np.asarray([row[key] for row in rows]) for key in ("bf_median", "base_median", "bf_frac", "base_frac")}
        axes[0].plot(distance, values["bf_median"], color=color, label=f"{clip_id[:8]} dist(B,F)")
        axes[0].plot(distance, values["base_median"], color=color, linestyle="--", alpha=0.6, label=f"{clip_id[:8]} baseline")
        axes[1].plot(distance, values["bf_frac"], color=color, label=f"{clip_id[:8]} dist(B,F)")
        axes[1].plot(distance, values["base_frac"], color=color, linestyle="--", alpha=0.6, label=f"{clip_id[:8]} baseline")
    for axis, ylabel, text in (
        (axes[0], "1 - cosine", "median per-patch distance"),
        (axes[1], "fraction", f"fraction of patches with distance > {threshold}"),
    ):
        axis.set_title(text)
        axis.legend(fontsize=7)
        _style(axis, ylabel)
    fig.suptitle("DINOv2 patch tokens, all clips (solid: dist(B,F); dashed: natural-change baseline)", fontsize=12)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- 画图：逐对散点
def scatter_panel(axis, x, metrics, labels, title, ylabel):
    """在一个坐标轴上画若干条逐对散点及其滑动平均趋势线。metrics 是 analyze.pair_metrics 的输出。"""
    for key, legend, color in labels:
        values = metrics[key]
        axis.scatter(x, values, s=7, alpha=0.3, color=color, edgecolors="none")
        axis.plot(x, moving_average(values), color=color, linewidth=1.8, label=legend)
    axis.axhline(0.0, color="black", linewidth=0.8)
    axis.set_title(title, fontsize=10)
    axis.set_ylabel(ylabel)
    axis.grid(alpha=0.25)


def plot_space_scatter(path, title, x, metrics):
    """整帧 / 池化空间的逐对散点图（3 行 x 2 列），两种口径的归一化顺序并排。

    第 1 行  方向余弦（左：先归一化再相减；右：先相减再归一化）
    第 2 行  偏差的模长（左右同上）
    第 3 行  同位姿差异、自然变化基线、超出基线的部分（整行）
    """
    raw_cos = tuple((key + "_raw", legend + " (raw)", color) for key, legend, color in COS_LABELS)
    raw_norm = tuple((key + "_raw", legend + " (raw)", color) for key, legend, color in NORM_LABELS)
    fig = plt.figure(figsize=(15, 11))
    grid = fig.add_gridspec(3, 2)
    fig.suptitle(title, fontsize=12)
    top_left = fig.add_subplot(grid[0, 0])
    scatter_panel(top_left, x, metrics, COS_LABELS, "direction cosines: normalize then subtract", "cosine")
    scatter_panel(fig.add_subplot(grid[0, 1]), x, metrics, raw_cos, "direction cosines: raw subtract", "cosine")
    scatter_panel(fig.add_subplot(grid[1, 0]), x, metrics, NORM_LABELS, "deviation sizes: normalize then subtract", "norm")
    scatter_panel(fig.add_subplot(grid[1, 1]), x, metrics, raw_norm, "deviation sizes: raw subtract", "norm (raw units)")
    bottom = fig.add_subplot(grid[2, :])
    scatter_panel(bottom, x, metrics, DIST_LABELS, "same-pose distance vs natural-change baseline", "1 - cosine")
    handles, legends = top_left.get_legend_handles_labels()
    fig.legend(handles, legends, loc="upper right", fontsize=9)
    fig.tight_layout(rect=(0, 0, 1, 0.97))
    fig.savefig(path, dpi=110)
    plt.close(fig)


# --------------------------------------------------------------------------- 画图：热力图
def plot_pair(path, title, thumbs, patch, patch_grid, index, keep=None):
    """选定一对帧的叠加热力图（2 行 x 3 列）。

    thumbs：{"F": [H,W,3], "B": ..., "Gt": ...} uint8 底图。
    patch：逐 patch 指标矩阵 {名称: [配对数, P]}，index 是这一对帧的下标。
    keep：提取时指定了遮蔽框的话，patch 的列只包含框外保留下来的位置，keep 是这些位置在
          完整 patch 网格上的展平下标。这里把它们放回原位置，被遮蔽的位置不显示颜色
          （底图上本来就是黑色）。
    上排：F / B / Gt 三张画面；下排：三张差异图以 60% 透明度叠在 B 画面上。
      1 - cos(B,F)        同位姿的回退帧与正向帧的差异
      1 - cos(B,Gt)       回退帧与正向时刻真实帧的差异
      cos(B-F, F-Gt)      红色 = 沿正向偏差的方向继续远离真实，蓝色 = 相反
    """
    fig, axes = plt.subplots(2, 3, figsize=(18, 6.5))
    fig.suptitle(title, fontsize=12)
    height, width = thumbs["B"].shape[:2]
    top_labels = (
        ("F", "generated forward frame"),
        ("B", "generated backtrack frame"),
        ("Gt", "ground truth at forward time"),
    )
    for axis, (key, label) in zip(axes[0], top_labels):
        axis.imshow(thumbs[key])
        axis.set_title(label)
        axis.axis("off")
    panels = (
        ("sim_BF", "1 - cos(B,F): same-pose difference", "magma", 0.0, 1.0),
        ("sim_BGt", "1 - cos(B,Gt)", "magma", 0.0, 1.0),
        ("cos_da", "cos(B-F, F-Gt): red = away from truth", "coolwarm", -1.0, 1.0),
    )
    cells = patch_grid[0] * patch_grid[1]
    for axis, (key, label, cmap_name, low, high) in zip(axes[1], panels):
        axis.imshow(thumbs["B"])
        if keep is None:
            values = patch[key][index].reshape(patch_grid)
        else:
            values = np.full(cells, np.nan)
            values[keep] = patch[key][index]
            values = values.reshape(patch_grid)
        if key.startswith("sim"):
            values = 1.0 - values
        # 热力图数组的第 0 行对应画面顶部。imshow 默认 origin="upper"，配合底图的坐标方向，
        # extent 必须写成 (左, 右, 下, 上) = (0, width, height, 0)，否则热力图会上下颠倒。
        # 被遮蔽的位置是 NaN，设成完全透明后不显示颜色。
        cmap = plt.get_cmap(cmap_name).copy()
        cmap.set_bad(alpha=0.0)
        heat = axis.imshow(
            values, extent=(0, width, height, 0), cmap=cmap, vmin=low, vmax=high, alpha=0.6, interpolation="nearest"
        )
        fig.colorbar(heat, ax=axis, fraction=0.046)
        axis.set_title(label)
        axis.axis("off")
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    fig.savefig(path, dpi=100)
    plt.close(fig)


# --------------------------------------------------------------------------- 主流程
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--features-root", required=True, type=Path,
                        help="extract_backtrack_features.py 的输出目录（每个 clip 一个子文件夹）")
    parser.add_argument("--out-dir", type=Path, default=None,
                        help="输出目录，默认 <features-root>/plots")
    parser.add_argument("--threshold", type=float, default=0.5,
                        help="“明显不同”的距离阈值：1 - 余弦 超过它的 patch 算明显变化")
    parser.add_argument("--show", type=int, nargs="*", default=[50, 150, 250],
                        help="为哪些回退距离各画一张叠加热力图（像素帧）")
    parser.add_argument("--chunk", type=int, default=16,
                        help="逐 patch 比较时每次载入内存的配对数（内存不足时调小）")
    args = parser.parse_args()

    out_dir = args.out_dir or (args.features_root / "plots")
    clip_dirs = sorted(path for path in args.features_root.iterdir() if (path / "meta.json").is_file())
    if not clip_dirs:
        raise SystemExit(f"没有找到任何 clip 文件夹: {args.features_root}")

    collected = []  # 汇总图用：(clip_id, 回退距离, rows)
    for clip_dir in clip_dirs:
        meta, data = load_clip(clip_dir)
        target = out_dir / clip_dir.name
        target.mkdir(parents=True, exist_ok=True)
        frames, turn = int(meta["frames"]), int(meta["turn"])
        title = f"{meta['slot']}  clip {meta['clip_id']}"

        # ---- 层次 1：整帧 / 池化空间的文本汇总 ----
        lines, _, spaces = analyze_clip(data, meta)
        print("\n".join(lines))
        print()
        if "dino_patch" not in data:
            print("  没有 *_dino_patch.npy，跳过逐 patch 比较。")
            continue

        # ---- 层次 2、3：整帧展平 + 逐 patch ----
        t_index, j_index = (np.asarray(values) for values in zip(*pixel_pairs(frames, turn)))
        generated, truth = data["dino_patch"]
        patch, flat = patch_metrics(generated, truth, t_index, j_index, chunk=args.chunk)
        np.savez(target / "patch_metrics.npz", **patch)
        np.savez(target / "flat_metrics.npz", **flat)
        rows = summarize(patch, flat, t_index, j_index, turn, args.threshold)
        write_csv(target / "pairs.csv", rows)
        distance = j_index - turn

        # ---- 整帧展平（不池化）整理成和其它空间相同的指标字典，画一组同版式的散点图 ----
        # flat 里存的是余弦相似度（flat_sim_*）和模长（flat_norm_*），这里换成 plot_space_scatter 需要的形式：
        # 距离 = 1 - 余弦；方向余弦和模长去掉 flat_ 前缀后原样使用。
        flat_space = {name[len("flat_"):]: value for name, value in flat.items() if not name.startswith("flat_sim_")}
        gap_flat = 1.0 - flat["flat_sim_BF"]
        baseline_flat = 1.0 - flat["flat_sim_GbGt"]
        flat_space.update(gap=gap_flat, baseline=baseline_flat, excess=gap_flat - baseline_flat,
                         e_f=1.0 - flat["flat_sim_FGt"], e_b=1.0 - flat["flat_sim_BGt"])
        print(f"  [逐 patch] 同位姿距离中位数 {np.median(1.0 - patch['sim_BF']):.3f} | "
              f"超过阈值 {args.threshold} 的 patch 占比 {((1.0 - patch['sim_BF']) > args.threshold).mean():.3f}"
              f"（基线 {((1.0 - patch['sim_GbGt']) > args.threshold).mean():.3f}）")
        collected.append((meta["clip_id"], distance, rows))

        if not HAVE_MPL:
            print(f"  数值已写入 {target}")
            continue

        plot_curves(target / "curves.png", title, distance, rows)
        for name, _, x, metrics, _ in spaces:
            plot_space_scatter(target / f"scatter_{name}.png", f"{title}  [{name}]", x, metrics)
        # 整帧展平、不池化的 DINOv2 特征（1705x768 直接拉平成一个向量）
        plot_space_scatter(target / "scatter_dino_flat.png", f"{title}  [dino_flat]", distance, flat_space)
        # 热力图的底图：没有保存缩略图时用黑色占位
        keep = data.get("keep", {}).get("dino")  # 提取时有遮蔽框的话，用它把 patch 放回原位置
        if keep is not None:
            title = f"{title}  [masked: rect {meta['mask_rect']}]"
        height, width = (int(value) for value in meta.get("dino_size", (434, 770)))
        patch_grid = (height // 14, width // 14)
        generated_thumbs, gt_thumbs = data.get("thumbs", (None, None))
        blank = np.zeros((240, 432, 3), dtype=np.uint8)
        for wanted in args.show:
            index = int(np.abs(distance - wanted).argmin())
            thumbs = {
                "F": generated_thumbs[int(t_index[index])] if generated_thumbs is not None else blank,
                "B": generated_thumbs[int(j_index[index])] if generated_thumbs is not None else blank,
                "Gt": gt_thumbs[int(t_index[index])] if gt_thumbs is not None else blank,
            }
            pair_title = (f"clip {meta['clip_id'][:8]}  forward frame {int(t_index[index])}  vs  "
                          f"backtrack frame {int(j_index[index])}  (distance {int(distance[index])})")
            plot_pair(target / f"pair_{int(j_index[index]):06d}.png", pair_title, thumbs, patch, patch_grid, index, keep)
        print(f"  图已写入 {target}")

    if HAVE_MPL and collected:
        plot_summary(out_dir / "summary_curves.png", collected, args.threshold)
        print(f"汇总图: {out_dir / 'summary_curves.png'}")
    if not HAVE_MPL:
        print("没有安装 matplotlib，只写出了 .npz 和 CSV。安装后重新运行即可出图：")
        print("  uv pip install --python $V/python matplotlib")


if __name__ == "__main__":
    main()
