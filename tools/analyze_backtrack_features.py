# -*- coding: utf-8 -*-
"""分析"先正向、后原路回退"实验的特征。只依赖 numpy，不需要显卡，不需要模型。

数据来自 extract_backtrack_features.py，它保存三类原始特征（不做任何池化）：
  *_latent.npy       Wan VAE latent            [150, 48, 30, 54]
  *_dino_patch.npy   DINOv2 完整 patch token   [597, 1705, 768]
  *_thumbs.npy       缩略图（只用于画图）      [597, 240, 432, 3] uint8

实验设置回顾：
  generated 共 N 帧，前 turn 帧沿原始相机正向，之后相机原路回退。
  因此回退段的第 j 帧与正向段的第 t = 2*turn-2-j 帧处在同一个相机位姿。

对每一对"同位姿"的帧，取四个特征：
  F  = generated 的正向帧 t          （较早生成，离真实首帧近）
  B  = generated 的回退帧 j          （较晚生成，同一位姿再次经过）
  Gt = 真实视频的第 t 帧             （与 F 同一时刻、同一位姿）
  Gb = 真实视频的第 j 帧             （与 B 同一时刻，但相机位姿不同；只用作"自然变化"基线）
  注意：不存在 B 的标准答案（真实视频没有相机回退），Gb 从不被当作 B 的真值。

本脚本负责"整帧 / 池化后"的空间，逐 patch 的比较见 compare_patch_features.py。

特征空间（每个空间单独报告）：
  latent_global  整个 latent 帧展平成一个向量
  latent_local   latent 的每个空间位置（48 通道）单独算，再对位置取平均
  dino_mean      1705 个 patch token 平均成一个整帧向量（由 patch token 现算）
  dino_grid      patch 网格平均池化成 4x7 个区域，每个区域单独算，再取平均（由 patch token 现算）

每个空间计算两组量：
  1. 距离（统一用 1 - 余弦；0 相同，2 相反；等于两个单位向量距离平方的一半）
       gap      = dist(B, F)     同位姿的正向帧与回退帧的差异
       baseline = dist(Gb, Gt)    真实视频在这两个时刻之间的变化（自然变化基线，偏大，见下）
       excess   = gap - baseline
       e_f      = dist(F, Gt)     正向帧自身的误差（同一时刻、同一位姿，是真实误差）
       e_b      = dist(B, Gt)     回退帧相对"正向时刻真实帧"的差异（含时间流逝带来的场景变化）
  2. 方向。先定义三个偏差向量：
       a = F - Gt（正向偏差）  b = B - Gt（回退偏差）  d = B - F（idea 里的偏差向量），恒有 d = b - a
     两种口径（结果并排给出，因为它们回答的问题略有不同）：
       先归一化再相减：F、B、Gt 先各自变成单位向量，再相减。与上面的余弦距离口径一致
                      （|a|^2 = 2 * e_f），不受特征模长逐帧变化的影响。
       先相减再归一化：直接相减得到 a、b、d，算余弦时再各自归一化。保留了特征模长的影响。
     每种口径下：
       cos(a,b)   正向偏差与回退偏差是否同向
       cos(d,a)   偏差向量是否沿正向偏差继续远离真实（接近 1 才支持 idea 的前提）
       cos(d,b)   同上，以回退帧自身的偏差为参照
       |b|/|a|    回退偏差相对正向偏差的大小
       一致性     不同帧的 d 两两之间的余弦均值（接近 1 才能提取出稳定的"漂移方向"）

汇总方式：分段数字是按回退距离由近到远等分成 6 段的均值；其余是截尾均值
（去掉最小 20% 和最大 20% 后平均）。逐对的散点图见 compare_patch_features.py。

已知局限：
  * latent 的余弦距离接近饱和（任意两帧都在 0.7 左右），这一空间的数字基本不可信。
  * baseline 用的两帧在真实视频里位姿不同，所以偏大，excess 整体偏负。
  * e_b、|b|/|a| 混有时间流逝带来的真实场景变化，靠近折返点的分段受影响最小。
  * 画面中运动的人物没有被排除。需要排除时，在提取脚本里用 --rect 指定遮蔽框，
    提取阶段就会丢弃框内的 patch 和 latent 位置（见 extract_backtrack_features.py）。
  * 折返点 turn 为奇数时 latent 层面无法精确配对，脚本会报错。

用法:
  python tools/analyze_backtrack_features.py --features-root /workspace/solarwm-features/backtrack-597
"""
import argparse
import json
from pathlib import Path

import numpy as np

BIN_COUNT = 6  # 按回退距离等分成几段
TRIM = 5  # 截尾比例：两端各去掉 1/TRIM
DEFAULT_GRID = (4, 7)  # DINO patch 网格池化成的区域数（实际以 meta.json 为准）
SIM_NAMES = ("sim_BF", "sim_FGt", "sim_BGt", "sim_GbGt")  # 相似度（patch 级，供 compare 脚本使用）
COS_NAMES = ("cos_da", "cos_db", "cos_ab")  # 方向余弦（patch 级，供 compare 脚本使用）
NORM_NAMES = ("norm_a", "norm_b", "norm_d")  # 偏差向量的模长（整帧展平后使用）


# --------------------------------------------------------------------------- 基础工具
def unit(x):
    """[N, ...] -> [N, D]：每个样本整帧展平，并归一化到单位长度（零向量保持为零）。"""
    flat = np.asarray(x, dtype=np.float32).reshape(len(x), -1)
    return flat / (np.linalg.norm(flat, axis=1, keepdims=True) + 1e-8)


def _unit_last(x):
    """沿最后一维（特征维）归一化，形状不变。输入可以是 [N,D]、[N,P,D]。"""
    array = np.asarray(x, dtype=np.float32)
    return array / (np.linalg.norm(array, axis=-1, keepdims=True) + 1e-8)


def _cos(x, y):
    """沿最后一维的余弦：[N,D] -> [N]；[N,P,D] -> [N,P]。"""
    return (_unit_last(x) * _unit_last(y)).sum(-1)


def cosine_rows(a, b):
    """逐行余弦：a、b 都是 [N, D]（输入无需归一化）。"""
    return np.sum(unit(a) * unit(b), axis=1)


def distance(x, y):
    """x、y 形状相同，都是 [N, ...]。返回 [N] 的距离（1 - 余弦）。

    二维输入 [N, D]：整个向量算一次余弦（全局距离）。
    三维以上输入 [N, P, ..., D]：对每个位置各自沿 D 算余弦，再对位置取平均（局部距离）。
    """
    if x.ndim == 2:
        return 1.0 - np.sum(unit(x) * unit(y), axis=1)
    xu = _unit_last(x)
    yu = _unit_last(y)
    return 1.0 - np.sum(xu * yu, axis=-1).mean(axis=tuple(range(1, xu.ndim - 1)))


def trimean(values):
    """截尾均值：排序后去掉两端各 1/TRIM，取中间部分的平均。"""
    values = np.asarray(values, dtype=np.float64)
    if len(values) == 0:
        return float("nan")
    ordered = np.sort(values)
    cut = len(ordered) // TRIM
    return float(ordered[cut : len(ordered) - cut or None].mean())


def bins(values, count=BIN_COUNT):
    """按顺序（回退距离由近到远）等分成 count 段，返回每段均值的字符串。"""
    values = np.asarray(values, dtype=np.float64)
    edges = np.linspace(0, len(values), count + 1).astype(int)
    return " ".join(f"{values[edges[i] : edges[i + 1]].mean():8.4f}" for i in range(count))


def pairwise_cosine(rows):
    """一组向量的两两余弦均值，用来衡量"方向是否一致"。"""
    normalized = unit(rows)
    gram = normalized @ normalized.T
    upper = gram[np.triu_indices(len(normalized), k=1)]
    return float(upper.mean())


# --------------------------------------------------------------------------- 帧配对
def pixel_pairs(frames, turn):
    """像素帧层面的同位姿配对：(t, j)，j = 2*turn-2-t，按 j 从小到大（回退距离由近到远）。"""
    pairs = []
    for t in range(1, turn - 1):  # 正向段内部：t = 1 .. turn-2
        j = 2 * turn - 2 - t
        if turn <= j <= frames - 1:
            pairs.append((t, j))
    pairs.sort(key=lambda pair: pair[1])
    return pairs


def latent_pairs(frames, turn):
    """latent 帧层面的同位姿配对：(k_forward, k_backtrack)，按 k_backtrack 从小到大。

    Wan 的 VAE 在时间上 4 倍压缩，latent 第 k 帧对应像素 4k-3 .. 4k，模型用像素 4k-3 的
    位姿作为该 latent 帧的相机。于是回退 latent k 与正向 latent k' 同位姿的条件是：
        2*turn-2-(4k-3) = 4k'-3   即   k' = turn/2 + 1 - k     （要求 turn 是偶数）
    额外要求：正向 latent 组完全落在正向段内（4k' <= turn-1），且回退 latent 组完全落在回退段内。
    注意这是一个近似：一个 latent 帧编码了 4 个像素帧，只有其中的锚点帧位姿严格相同。
    """
    latent_frames = 1 + (frames - 1) // 4
    pairs = []
    for k in range(1, latent_frames):
        pose = 4 * k - 3
        if pose < turn or pose > frames - 1:
            continue  # 这个 latent 组没有完全落在回退段内
        t = 2 * turn - 2 - pose
        if t < 1 or (t + 3) % 4:
            continue  # 找不到位姿恰好对应的正向像素帧（turn 为奇数时会全部跳过）
        k_forward = (t + 3) // 4
        if 4 * k_forward > turn - 1:
            continue  # 正向 latent 组跨过了折返点
        pairs.append((k_forward, k))
    pairs.sort(key=lambda pair: pair[1])
    return pairs


# --------------------------------------------------------------------------- 逐对指标
def direction_metrics(B, F, Gt, *, per_position):
    """方向类指标。B、F、Gt 形状相同 [N, ...]，返回 {名称: [N] 数组}。

    per_position=True：把 [N, P, D] 的每个位置 p 当作一个独立的小特征，沿 D 归一化后得到
                       每个位置自己的 a_p / b_p / d_p，余弦和模长在位置之间取平均。
    per_position=False：把整帧展平成一个长向量，只得到一个 a / b / d。
    两种口径的结果用后缀区分：无后缀 = 先归一化再相减；_raw = 先相减再归一化。
    另外返回 _d / _d_raw（展平后的偏差向量本身），供一致性计算使用。
    """
    out = {}
    total = len(B)

    def prepare(x, normalize):
        array = _unit_last(x) if normalize else np.asarray(x, dtype=np.float32)
        if per_position:  # 把所有"位置维"（中间各维）合成一维：[N, ..., D] -> [N, P, D]
            return array.reshape(len(x), -1, array.shape[-1])
        return array.reshape(total, -1)  # 整帧：展平成一个长向量 [N, P*D]

    reduce_positions = (lambda values: values.mean(axis=1)) if per_position else (lambda values: values)
    for suffix, normalize in (("", True), ("_raw", False)):
        f, b, g = prepare(F, normalize), prepare(B, normalize), prepare(Gt, normalize)
        a, bias, d = f - g, b - g, b - f  # 正向偏差 / 回退偏差 / 偏差向量（d = bias - a）
        out["cos_ab" + suffix] = reduce_positions(_cos(a, bias))
        out["cos_da" + suffix] = reduce_positions(_cos(d, a))
        out["cos_db" + suffix] = reduce_positions(_cos(d, bias))
        norm_a, norm_b, norm_d = (np.linalg.norm(v, axis=-1) for v in (a, bias, d))
        out["norm_a" + suffix] = reduce_positions(norm_a)
        out["norm_b" + suffix] = reduce_positions(norm_b)
        out["norm_d" + suffix] = reduce_positions(norm_d)
        out["_d" + suffix] = d.reshape(total, -1)
    return out


def pair_metrics(B, F, Gt, Gb, *, per_position):
    """对一组已配好对的特征计算全部逐对指标（距离 + 两种口径的方向）。

    B、F、Gt、Gb 形状相同 [N, ...]，按回退距离由近到远排列。
    per_position 的含义见 direction_metrics；距离类指标里它对应"逐位置算余弦再平均"。
    per_position=False 时先把每个特征展平成一个整帧向量（[N, ..., D] -> [N, P*D]）。
    """
    if not per_position:
        B, F, Gt, Gb = (np.asarray(value, dtype=np.float32).reshape(len(value), -1) for value in (B, F, Gt, Gb))
    gap = distance(B, F)  # 同位姿的正向帧与回退帧的差异
    baseline = distance(Gb, Gt)  # 真实视频在两个时刻之间的自然变化
    metrics = {
        "gap": gap,
        "baseline": baseline,
        "excess": gap - baseline,  # 扣掉自然变化后的残差
        "e_f": distance(F, Gt),  # 正向帧自身的误差
        "e_b": distance(B, Gt),  # 回退帧相对"正向时刻真实帧"的差异
    }
    metrics.update(direction_metrics(B, F, Gt, per_position=per_position))
    return metrics


def patch_metrics(generated, truth, t_index, j_index, *, chunk=16):
    """逐 patch 比较（不池化）。generated、truth 是 [T, P, D] 的 patch token（可用内存映射）。

    每次只在内存里放 `chunk` 对帧。返回 (patch, flat)：
      patch：每个量是 [配对数, P] 的 float32 矩阵
        sim_*   两个帧在同一位置的 patch 特征的余弦相似度
        cos_*   每个 patch 自己的 a_p / b_p / d_p 之间的方向余弦（两种口径）
      flat：把整帧 [P, D] 展平成一个长向量后的整体量，每个是 [配对数]（两种口径）
        展平后的余弦等价于"逐 patch 余弦按两个 patch 模长的乘积加权"，模长大的 patch 权重更大。
    名称里的 B/F/Gt/Gb 含义同 pair_metrics。
    """
    total, patches, dimension = generated.shape
    names_patch = (*SIM_NAMES, *COS_NAMES, *(name + "_raw" for name in COS_NAMES))
    flat_extra = (*COS_NAMES, *(name + "_raw" for name in COS_NAMES),
                  *NORM_NAMES, *(name + "_raw" for name in NORM_NAMES))
    names_flat = (*("flat_" + name for name in SIM_NAMES), *("flat_" + name for name in flat_extra))
    patch = {name: np.empty((len(t_index), patches), dtype=np.float32) for name in names_patch}
    flat = {name: np.empty(len(t_index), dtype=np.float32) for name in names_flat}

    for start in range(0, len(t_index), chunk):
        select = slice(start, start + chunk)
        B, F = generated[j_index[select]].astype(np.float32), generated[t_index[select]].astype(np.float32)
        Gt, Gb = truth[t_index[select]].astype(np.float32), truth[j_index[select]].astype(np.float32)
        n = len(B)
        # ---- 逐 patch ----
        b_unit, f_unit, g_unit = _unit_last(B), _unit_last(F), _unit_last(Gt)
        a, bias, d = f_unit - g_unit, b_unit - g_unit, b_unit - f_unit
        f_raw, b_raw, g_raw = F, B, Gt
        a_raw, bias_raw, d_raw = f_raw - g_raw, b_raw - g_raw, b_raw - f_raw
        values = {
            "sim_BF": _cos(B, F), "sim_FGt": _cos(F, Gt), "sim_BGt": _cos(B, Gt), "sim_GbGt": _cos(Gb, Gt),
            "cos_da": _cos(d, a), "cos_db": _cos(d, bias), "cos_ab": _cos(a, bias),
            "cos_da_raw": _cos(d_raw, a_raw), "cos_db_raw": _cos(d_raw, bias_raw), "cos_ab_raw": _cos(a_raw, bias_raw),
        }
        for name, value in values.items():
            patch[name][select] = value
        # ---- 整帧展平：[n, P, D] -> [n, P*D] ----
        bf, ff, gf, gbf = (array.reshape(n, -1) for array in (B, F, Gt, Gb))
        a_u, b_u, d_u = _unit_last(ff) - _unit_last(gf), _unit_last(bf) - _unit_last(gf), _unit_last(bf) - _unit_last(ff)
        a_r, b_r, d_r = ff - gf, bf - gf, bf - ff
        flat_values = {
            "flat_sim_BF": _cos(bf, ff), "flat_sim_FGt": _cos(ff, gf),
            "flat_sim_BGt": _cos(bf, gf), "flat_sim_GbGt": _cos(gbf, gf),
            "flat_cos_da": _cos(d_u, a_u), "flat_cos_db": _cos(d_u, b_u), "flat_cos_ab": _cos(a_u, b_u),
            "flat_cos_da_raw": _cos(d_r, a_r), "flat_cos_db_raw": _cos(d_r, b_r), "flat_cos_ab_raw": _cos(a_r, b_r),
        }
        # 整帧展平后的三个偏差向量的模长（两种口径），供 scatter_dino_flat.png 的第 2 行使用
        for suffix, vectors in (("", (a_u, b_u, d_u)), ("_raw", (a_r, b_r, d_r))):
            for name, vector in zip(NORM_NAMES, vectors):
                flat_values["flat_" + name + suffix] = np.linalg.norm(vector, axis=-1)
        for name, value in flat_values.items():
            flat[name][select] = value
    return patch, flat


# --------------------------------------------------------------------------- 读取特征
def pooled_dino(tokens, patch_grid, grid, keep=None):
    """由完整 patch token [T, P, D] 现算两种池化特征（分块处理，控制内存）。

    patch_grid 是 DINO 的 patch 网格尺寸 (行数, 列数)，grid 是要池化成的区域数 (行数, 列数)。
    返回 (mean [T, D], grid_feat [T, gx*gy, D])。区域池化的边界与 PyTorch 的
    adaptive_avg_pool2d 一致：第 i 个区域覆盖 patch 行 [floor(i*H/out), ceil((i+1)*H/out))。

    keep 不为空时，tokens 是"遮蔽后只保留框外 patch"的 [T, K, D]，keep 是这 K 个 patch 在完整
    网格上的展平下标。此时整帧平均和区域平均都只在保留下来的 patch 上计算；一个区域里
    一个保留下来的 patch 都没有时，该区域的特征为 NaN，调用方会把这些区域去掉。
    """
    total, patches, dimension = tokens.shape
    grid_h, grid_w = patch_grid
    out_h, out_w = grid

    def bounds(size, out):
        return [(int(np.floor(i * size / out)), int(np.ceil((i + 1) * size / out))) for i in range(out)]

    rows, cols = bounds(grid_h, out_h), bounds(grid_w, out_w)
    mean = np.empty((total, dimension), dtype=np.float32)
    grid_feat = np.empty((total, out_h * out_w, dimension), dtype=np.float32)
    for start in range(0, total, 32):
        block = np.asarray(tokens[start : start + 32], dtype=np.float32)  # [b, P, D]
        if keep is None:
            mean[start : start + len(block)] = block.mean(axis=1)
            cells = block.reshape(len(block), grid_h, grid_w, dimension)
        else:
            # 把保留下来的 K 个 patch 放回完整网格上的原位置，被遮蔽的位置填 NaN，
            # 之后用 nanmean 统计，被遮蔽的 patch 就不会进入任何平均。
            full = np.full((len(block), grid_h * grid_w, dimension), np.nan, dtype=np.float32)
            full[:, keep, :] = block
            mean[start : start + len(block)] = block.mean(axis=1)  # 整帧平均：只用保留下来的 patch
            cells = full.reshape(len(block), grid_h, grid_w, dimension)
        average = (lambda region: np.nanmean(region, axis=(1, 2))) if keep is not None else (
            lambda region: region.mean(axis=(1, 2))
        )
        position = 0
        for row_start, row_end in rows:
            for col_start, col_end in cols:
                grid_feat[start : start + len(block), position] = average(cells[:, row_start:row_end, col_start:col_end])
                position += 1
    if keep is not None:
        # 整块都在遮蔽框内的区域没有任何保留下来的 patch，去掉这些区域，避免结果里出现 NaN
        valid = ~np.isnan(grid_feat).any(axis=(0, 2))
        grid_feat = grid_feat[:, valid]
    return mean, grid_feat


def load_clip(clip_dir):
    """读取一个 clip 的特征文件夹，返回 (meta, data)。

    data 是 {名称: (generated, gt)}，包含：
      latent      [150, 48, 30, 54]；提取时指定了遮蔽框则是 [150, 48, Kz]（只含框外的位置）
      dino_patch  [597, 1705, 768]  float16（内存映射，不整体载入内存）；遮蔽时是 [597, K, 768]
      dino_mean   [597, 768]        由 dino_patch 现算
      dino_grid   [597, 28, 768]    由 dino_patch 现算（遮蔽时整块在框内的区域会被去掉）
      thumbs      [597, 240, 432, 3] uint8（可选，只有画图用）
      keep        {"dino": [K], "latent": [Kz]}（可选）遮蔽时保留下来的位置在完整网格上的下标
    """
    meta = json.loads((clip_dir / "meta.json").read_text(encoding="utf-8"))
    height, width = (int(value) for value in meta.get("dino_size", (434, 770)))  # DINO 输入尺寸
    patch_grid = (height // 14, width // 14)
    # 提取时如果指定了遮蔽框，特征文件里只有框外的位置；keep 记录它们在完整网格上的位置。
    keep_path = clip_dir / "keep_index.npz"
    keep = dict(np.load(keep_path)) if keep_path.is_file() else {}

    def load(name, mmap=False):
        path = clip_dir / f"{name}.npy"
        if not path.is_file():
            return None
        return np.load(path, mmap_mode="r") if mmap else np.load(path)

    data = {}
    for key, mmap in (("latent", False), ("dino_patch", True), ("thumbs", False)):
        generated, gt = load(f"generated_{key}", mmap), load(f"gt_{key}", mmap)
        if generated is not None and gt is not None:
            data[key] = (generated, gt)
    if keep:
        data["keep"] = keep  # 画热力图时用来把保留的 patch 放回原位置
    if "dino_patch" in data:
        grid = tuple(int(value) for value in meta.get("dino_grid", DEFAULT_GRID))
        pooled = [pooled_dino(tokens, patch_grid, grid, keep.get("dino")) for tokens in data["dino_patch"]]
        data["dino_mean"] = (pooled[0][0], pooled[1][0])
        data["dino_grid"] = (pooled[0][1], pooled[1][1])
    return meta, data


# --------------------------------------------------------------------------- 文本汇总
def build_spaces(data, frames, turn):
    """把 data 里的特征配好对并算出逐对指标。

    返回 [(空间名, 是否逐位置, 回退距离数组, 指标字典, 正向段误差曲线), ...]。
    指标字典的每个值都是 [配对数] 的数组（见 pair_metrics）。
    """
    t_pixel, j_pixel = (np.asarray(values) for values in zip(*pixel_pairs(frames, turn)))
    forward_end = (turn - 1) // 4 + 1  # 正向段覆盖的 latent 帧数
    t_latent, j_latent = (np.asarray(values) for values in zip(*latent_pairs(frames, turn)))
    spaces = []
    for name, key, per_position, kind in (
        ("latent_global", "latent", False, "latent"),
        ("latent_local", "latent", True, "latent"),  # 把通道维挪到最后，按位置逐点比较
        ("dino_mean", "dino_mean", False, "pixel"),
        ("dino_grid", "dino_grid", True, "pixel"),
    ):
        if key not in data:
            continue
        generated, gt = data[key]
        if per_position and key == "latent":
            generated, gt = np.moveaxis(generated, 1, -1), np.moveaxis(gt, 1, -1)
        if kind == "latent":
            t_index, j_index = t_latent, j_latent
            x = 4 * j_latent - 3 - turn  # 用锚点像素帧的位姿换算成"回退距离"
        else:
            t_index, j_index = t_pixel, j_pixel
            x = j_pixel - turn
        metrics = pair_metrics(generated[j_index], generated[t_index], gt[t_index], gt[j_index], per_position=per_position)
        forward_frames = forward_end if kind == "latent" else turn
        curve = distance(generated[:forward_frames], gt[:forward_frames])
        spaces.append((name, per_position, x, metrics, curve))
    return spaces


def evaluate(name, per_position, metrics, forward_curve):
    """把一个空间的逐对指标整理成可打印的文本和一个用于汇总的小字典。"""
    total = len(metrics["gap"])
    cut = max(total // TRIM, 5)  # 方向类指标只用中间 60%：折返点附近 d 接近 0，方向没有意义
    middle = slice(cut, total - cut)
    summary = {}
    lines = [f"  [{name}]（{'逐位置算，再对位置取平均' if per_position else '整帧展平成一个向量'}）"]
    lines.append(
        f"    同位姿差异 gap {trimean(metrics['gap']):.4f} | 自然变化基线 {trimean(metrics['baseline']):.4f} | "
        f"超出基线 excess {trimean(metrics['excess']):+.4f}"
    )
    lines.append(f"      按回退距离分段  gap      {bins(metrics['gap'])}")
    lines.append(f"                      baseline {bins(metrics['baseline'])}")
    lines.append(f"                      excess   {bins(metrics['excess'])}")
    summary["excess"] = trimean(metrics["excess"])
    for key in ("e_f", "e_b"):
        summary[key] = trimean(metrics[key])
    for suffix, label in (("", "先归一化再相减"), ("_raw", "先相减再归一化")):
        ratio = metrics["norm_b" + suffix] / (metrics["norm_a" + suffix] + 1e-8)
        consistency = pairwise_cosine(metrics["_d" + suffix][middle])
        lines.append(
            f"    方向（{label}）: e_f {summary['e_f']:.4f} | e_b {summary['e_b']:.4f} | "
            f"|b|/|a| {trimean(ratio):.2f} | cos(a,b) {metrics['cos_ab' + suffix][middle].mean():+.3f} | "
            f"cos(d,a) {metrics['cos_da' + suffix][middle].mean():+.3f} | "
            f"cos(d,b) {metrics['cos_db' + suffix][middle].mean():+.3f} | 一致性 {consistency:+.3f}"
        )
        summary["ratio" + suffix] = trimean(ratio)
        summary["cos_ab" + suffix] = float(metrics["cos_ab" + suffix][middle].mean())
        summary["cos_da" + suffix] = float(metrics["cos_da" + suffix][middle].mean())
        summary["consistency" + suffix] = consistency
    lines.append(f"    正向段误差曲线（生成 vs 真实，同一时刻同一位姿，按时间分段）{bins(forward_curve)}")
    return lines, summary


def analyze_clip(data, meta):
    """分析一个 clip，返回 (文本行, {空间名: 汇总字典}, build_spaces 的完整结果)。"""
    frames, turn = int(meta["frames"]), int(meta["turn"])
    if not latent_pairs(frames, turn) and "latent" in data:
        raise SystemExit(f"{meta['slot']}: latent 帧配对为空（折返点 {turn} 不是偶数？），请检查 frames/turn")
    spaces = build_spaces(data, frames, turn)
    if not spaces:
        raise SystemExit(f"{meta['slot']}: 没有可分析的特征")
    lines = [f"== {meta['slot']}  clip {meta['clip_id']}  (frames={frames}, turn={turn})"]
    summaries = {}
    for name, per_position, _, metrics, curve in spaces:
        lines.append(f"  （配对数 {len(metrics['gap'])}）")
        text, summaries[name] = evaluate(name, per_position, metrics, curve)
        lines.extend(text)
    return lines, summaries, spaces


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--features-root", required=True, type=Path,
                        help="extract_backtrack_features.py 的输出目录（每个 clip 一个子文件夹）")
    args = parser.parse_args()

    clip_dirs = sorted(path for path in args.features_root.iterdir() if (path / "meta.json").is_file())
    if not clip_dirs:
        raise SystemExit(f"没有找到任何 clip 文件夹: {args.features_root}")

    all_summaries = {}  # {空间名: [各 clip 的汇总字典]}
    for clip_dir in clip_dirs:
        meta, data = load_clip(clip_dir)
        lines, summaries, _ = analyze_clip(data, meta)
        print("\n".join(lines))
        print()
        for name, summary in summaries.items():
            all_summaries.setdefault(name, []).append(summary)

    # --- 所有 clip 的汇总表：每个空间一行，数值是各 clip 截尾均值的平均 ---
    print("== 汇总（各 clip 的平均；方向类两列并排给出两种口径）")
    print(f"  {'空间':14s} {'excess':>8s} {'e_f':>8s} {'e_b':>8s} | {'cos(a,b)':>8s} {'cos(d,a)':>8s} {'一致性':>7s} | "
          f" {'cos(a,b)原始':>11s} {'cos(d,a)原始':>11s} {'一致性原始':>10s}")
    for name, items in all_summaries.items():
        average = lambda key: float(np.mean([item[key] for item in items]))  # noqa: E731
        print(f"  {name:14s} {average('excess'):>+8.4f} {average('e_f'):>8.4f} {average('e_b'):>8.4f} | "
              f"{average('cos_ab'):>+8.3f} {average('cos_da'):>+8.3f} {average('consistency'):>+7.3f} | "
              f"{average('cos_ab_raw'):>+11.3f} {average('cos_da_raw'):>+11.3f} {average('consistency_raw'):>+10.3f}")
    print()
    print("怎么读：")
    print("  * excess 明显 > 0            正反差异超出了场景自然变化")
    print("  * cos(d,a)、cos(d,b) 接近 1   回退帧沿正向偏差的方向继续远离真实（idea 的前提成立）")
    print("  * 一致性 接近 1               能提取出稳定的偏差方向；接近 0 则方向杂乱")
    print("  * 两种口径分别回答不同问题，趋势一致时结论才稳妥；不一致时说明特征模长的影响很大")
    print("  注：e_b 和 |b|/|a| 里含有时间流逝带来的真实场景变化，偏大不一定说明回退质量差；")
    print("      baseline 偏大（两帧位姿不同），所以 excess 偏负。")


if __name__ == "__main__":
    main()
