# -*- coding: utf-8 -*-
"""为"先正向、后原路回退"的实验提取原始特征，供 analyze_backtrack_features.py 和
compare_patch_features.py 分析。本脚本只负责"提取并保存"，不做任何池化和比较。

对每条样本处理两段视频，使用完全相同的解码和预处理：
  * generated : 本次推理生成的 video.mp4（864x480，共 --frames 帧）
  * gt        : 原始测试集真实视频（1920x1080），按流水线同样的方式缩放+裁剪到 864x480，
                取前 --frames 帧。前 --turn 帧的相机位姿与 generated 的正向段一致。

对两段视频各保存三类数据（每个 clip 一个文件夹）：
  1. Wan VAE latent      *_latent.npy      [150, 48, 30, 54]  float16
                          模型自身工作的空间，按 latent 帧（4 个像素帧一组）
  2. DINOv2 完整 patch    *_dino_patch.npy  [597, 1705, 768]  float16（约 1.5GB / 段视频）
                          每帧 31x55=1705 个 patch，每个 patch 768 维，未做任何池化或平均。
                          整帧平均、4x7 区域池化、整帧展平等都由分析脚本从它现算。
  3. 缩略图               *_thumbs.npy      [597, 240, 432, 3] uint8
                          只用于画热力图时当底图，不参与任何计算（--no-thumbs 可关闭）。

输出目录结构：
  <out-root>/<clip_id>/generated_latent.npy, generated_dino_patch.npy, generated_thumbs.npy
  <out-root>/<clip_id>/gt_latent.npy, gt_dino_patch.npy, gt_thumbs.npy, meta.json
每个 clip 约 3.4GB，主要是 patch token。

说明：
  * VAE 与推理时保持一致：权重转成 bfloat16，输入 [-1,1] 的 bfloat16 像素。
  * VAE 按时间分块编码，每块前面多带 3 个 latent 帧的上下文并在输出时丢弃。分块是否
    必要、边界差异有多大，都没有验证过（VAE 编码器本身是按帧组迭代带缓存的）。
  * 需要 GPU；DINOv2 用 transformers 的 AutoModel 加载，--dino-path 可以是本地目录（离线）。

遮蔽（--rect 或 --rect-frac，可选）：
  给定视频画面上的一个长方形区域（例如人物所在的位置）后，对生成视频和真实视频做同样
  的三步处理，目的在于让被遮蔽区域的特征不参与后续任何比较：
    1. 提取特征之前，先把这块区域在像素上涂黑（[-1,1] 中取 -1）。
    2. 落在遮蔽区域内的 DINOv2 patch 不保存：patch 中心在矩形内的 patch 被丢弃，
       其余 patch 照常保存。保存形状变为 [597, K, 768]，K 是保留下来的 patch 数。
    3. 落在遮蔽区域内的 latent 位置不保存：每个 latent 位置对应画面上 16x16 像素，
       中心在矩形内的位置被丢弃。保存形状变为 [150, 48, Kz]。
  保留下来的是哪些位置，记录在每个 clip 的 keep_index.npz 里（dino 和 latent 两个下标数组，
  都是在未遮蔽的完整网格上的展平下标），画热力图时用它在原位置上显示。
  不指定遮蔽区域时，行为和保存格式与之前完全相同。
  局限：DINOv2 和 VAE 的每个位置都会参考周围画面，所以紧邻黑框的保留位置仍会受到黑框
  的影响，这一部分无法通过丢弃位置消除。

用法示例:
  HF_HUB_OFFLINE=1 $V/python tools/extract_backtrack_features.py \
    --run-root /workspace/solarwm-outputs/wan5-597-backtrack --pass ema_self_forcing_nfe4 \
    --source-root $SOLAR_TEST_ROOT --source-index $SOLAR_TEST_ROOT/probe/wan-probe.jsonl \
    --vae $SOLAR_MODEL_ROOT/SolarWM-5B-base/vae/Wan2.2_VAE.pth \
    --dino-path /workspace/solarwm-data/models/dinov2-base \
    --out-root /workspace/solarwm-features/backtrack-597 --frames 597 --turn 300 \
    --rect 312 140 240 260
"""
import argparse
import json
import tarfile
from pathlib import Path

import numpy as np

# DINOv2 的标准输入归一化常数（ImageNet 均值/标准差）
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
# DINOv2 ViT-B/14 的 patch 大小是 14，输入尺寸取 14 的倍数；434x770 与 480x864 的长宽比接近
DINO_HEIGHT, DINO_WIDTH = 434, 770
DINO_GRID = (4, 7)  # patch 网格进一步平均池化成 4x7 个区域
MODEL_HEIGHT, MODEL_WIDTH = 480, 864  # 模型分辨率，与配置里的 data.height / data.width 一致
THUMB_HEIGHT, THUMB_WIDTH = 240, 432  # 缩略图尺寸（模型分辨率的一半），只用于画图


# --------------------------------------------------------------------------- 样本定位
def resolve_slots(run_root: Path, pass_name: str, source_index: Path):
    """把每个推理 slot 对应回原始测试集的索引行。

    slot 目录里的 manifest.json 记录了样本的 sample_id，形如 "BACKTRACK/abot/<clip_id>"；
    用其中的 clip_id 在小索引里找到原始样本的索引行（含视频成员名、所在分片）。
    返回 [(slot_dir, clip_id, source_row), ...]。
    """
    rows_by_clip = {}
    with source_index.open("r", encoding="utf-8") as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            rows_by_clip[str(row["sample_id"]).split("/")[-1]] = row

    pass_dir = run_root / "generation" / pass_name
    if not pass_dir.is_dir():
        raise SystemExit(f"找不到 pass 目录: {pass_dir}")
    resolved = []
    for slot_dir in sorted(path for path in pass_dir.glob("slot-*") if path.is_dir()):
        manifest = json.loads((slot_dir / "manifest.json").read_text(encoding="utf-8"))
        clip_id = str(manifest["case"]["sample_id"]).split("/")[-1]
        row = rows_by_clip.get(clip_id)
        if row is None:
            raise SystemExit(f"{slot_dir.name}: 原始索引里找不到 clip {clip_id!r}")
        if not (slot_dir / "video.mp4").is_file():
            raise SystemExit(f"{slot_dir.name}: 没有 video.mp4")
        resolved.append((slot_dir, clip_id, row))
    if not resolved:
        raise SystemExit(f"pass 目录里没有 slot-*: {pass_dir}")
    return resolved


def read_gt_video_bytes(source_root: Path, row) -> bytes:
    """从原始测试集的 tar 分片里读出真实视频成员的原始字节（不解压到磁盘）。"""
    shard = source_root / row["shard"]
    with tarfile.open(shard, "r:") as tar:
        member = tar.getmember(row["video_member"])
        if not member.isfile():
            raise SystemExit(f"tar 成员不是普通文件: {row['video_member']}")
        return tar.extractfile(member).read()


# --------------------------------------------------------------------------- 视频解码
def decode_pixels(payload: bytes, frames: int):
    """用推理流水线自己的解码函数得到 [T,3,480,864] 的 bfloat16 像素，取值范围 [-1,1]。

    复用 decode_video 可以保证真实视频的缩放和裁剪与模型当时看到的完全一致
    （864x480 的生成视频分辨率已经匹配，不会被缩放或裁剪）。
    """
    import torch  # noqa: F401  (decode_video 依赖 torch + decord，延迟导入)
    from solar.backends.wan22.runtime.data import decode_video

    try:
        return decode_video(payload, range(frames), height=MODEL_HEIGHT, width=MODEL_WIDTH)
    except Exception as exc:  # 统一成清晰的报错
        raise SystemExit(f"解码视频失败（需要 0..{frames - 1} 帧）: {exc}") from exc


# --------------------------------------------------------------------------- VAE latent
def encode_latents(vae, pixels, *, interior: int, context: int):
    """把整段像素编码成 latent，按时间分块以控制显存。

    Wan 的因果 VAE 在时间上 4 倍压缩：latent 第 k 帧对应像素帧 4k-3 .. 4k（第 0 帧对应像素 0）。
    每块覆盖 latent 区间 [k0, k1)，并在前面多带 `context` 个 latent 帧的历史
    （因果模型需要前面的帧作为上下文），编码后把这部分丢掉，只保留 [k0, k1) 的结果。
    输入 [T,3,H,W]，输出 float32 numpy 数组 [latent_frames, 48, H/16, W/16]。
    """
    import torch

    total = pixels.shape[0]
    latent_frames = 1 + (total - 1) // 4
    device, dtype = vae_device_dtype(vae)
    pieces = []
    k0 = 0
    while k0 < latent_frames:
        k1 = min(k0 + interior, latent_frames)
        # 块的起点 latent：k0 往前多取 context 帧（不越界到 0 之前）
        start_latent = max(k0 - context, 0)
        first_pixel = 0 if start_latent == 0 else 4 * start_latent - 3
        last_pixel = 4 * k1 - 1  # 包含
        clip = pixels[first_pixel : last_pixel + 1].to(device, dtype)
        # Wan5BVAE.encode 期望 [B,C,T,H,W]，返回 [B,T',48,H/16,W/16]
        with torch.no_grad():
            encoded = vae.encode(clip.permute(1, 0, 2, 3).unsqueeze(0).contiguous())
        drop = k0 - start_latent  # 丢掉前面属于上下文的 latent 帧
        pieces.append(encoded[0, drop : drop + (k1 - k0)].float().cpu())
        k0 = k1
    latents = torch.cat(pieces, dim=0)
    if latents.shape[0] != latent_frames:
        raise SystemExit(f"latent 帧数不对: 得到 {latents.shape[0]}，期望 {latent_frames}")
    return latents.numpy()


def vae_device_dtype(vae):
    """返回 VAE 参数所在的设备和 dtype；像素在送入前转成同样的设备和 dtype。

    Wan5BVAE 本身只是个包装类（不是 nn.Module），真正的模型挂在它的 .module 属性上。
    """
    import torch

    parameter = next(vae.module.parameters())
    return parameter.device, parameter.dtype


# --------------------------------------------------------------------------- DINOv2
def load_dino(path: str):
    """加载 DINOv2（transformers 的 AutoModel），返回 eval 模式的模型。"""
    from transformers import AutoModel

    model = AutoModel.from_pretrained(path)
    return model.eval().requires_grad_(False)


def dino_tokens(model, pixels, *, device, batch_size: int):
    """逐像素帧提取 DINOv2 的完整 patch token，不做任何池化。

    输入像素 [T,3,480,864]（[-1,1]）。流程：还原到 0..255 -> 缩放到 DINO 尺寸 ->
    ImageNet 归一化 -> 分批过模型 -> 去掉 CLS token。
    返回 float16 numpy 数组 [T, 1705, 768]（T 帧，每帧 31x55=1705 个 patch，每个 patch 768 维）。
    整帧平均、4x7 区域池化、整帧展平等都由分析脚本从它现算，这里不保存池化后的版本。
    """
    import torch
    import torch.nn.functional as F

    mean = torch.tensor(IMAGENET_MEAN, device=device).view(1, 3, 1, 1) * 255.0
    std = torch.tensor(IMAGENET_STD, device=device).view(1, 3, 1, 1) * 255.0
    total = pixels.shape[0]
    tokens = None
    with torch.no_grad():
        for start in range(0, total, batch_size):
            # [-1,1] -> [0,255]，与 0..255 的均值/标准差相匹配
            frames = ((pixels[start : start + batch_size].float().clamp(-1, 1) + 1.0) * 127.5).to(device)
            frames = F.interpolate(frames, size=(DINO_HEIGHT, DINO_WIDTH), mode="bilinear", align_corners=False)
            frames = (frames - mean) / std
            with torch.autocast("cuda", dtype=torch.bfloat16):
                hidden = model(frames).last_hidden_state  # [B,1+P,D]，第一个是 CLS
            patches = hidden[:, 1:]  # [B,P,D]
            if tokens is None:  # 按第一批的输出确定维度，预分配整段内存
                tokens = np.empty((total, patches.shape[1], patches.shape[2]), dtype=np.float16)
            tokens[start : start + patches.shape[0]] = patches.half().cpu().numpy()
    return tokens


def thumbnails(pixels, height: int, width: int):
    """把像素缩成小图，保存下来只为画热力图时当底图，不参与任何计算。

    输入 [T,3,480,864]（[-1,1]），输出 uint8 [T,height,width,3]（0..255，通道在最后）。
    分批处理以限制内存。
    """
    import torch
    import torch.nn.functional as F

    total = pixels.shape[0]
    out = np.empty((total, height, width, 3), dtype=np.uint8)
    for start in range(0, total, 32):
        block = pixels[start : start + 32].float()
        block = F.interpolate(block, size=(height, width), mode="bilinear", align_corners=False)
        out[start : start + len(block)] = ((block.clamp(-1, 1) + 1.0) * 127.5).round().byte().permute(0, 2, 3, 1).cpu().numpy()
    return out


# --------------------------------------------------------------------------- 遮蔽
def resolve_rect(args, width: int, height: int) -> tuple[int, int, int, int] | None:
    """把命令行给的遮蔽框换算成像素坐标（视频原始分辨率），并裁剪到画面范围内。

    没有给 --rect / --rect-frac 时返回 None（不遮蔽）。
    """
    if args.rect_frac is not None:
        fx, fy, fw, fh = (float(value) for value in args.rect_frac)
        if any(value < 0 for value in (fx, fy, fw, fh)) or any(value > 1 for value in (fx, fy, fw, fh)):
            raise SystemExit("--rect-frac 的四个数都必须在 0 到 1 之间")
        x, y, w, h = int(round(fx * width)), int(round(fy * height)), int(round(fw * width)), int(round(fh * height))
    elif args.rect is not None:
        x, y, w, h = (int(value) for value in args.rect)
    else:
        return None
    if w <= 0 or h <= 0:
        raise SystemExit("遮蔽框的宽和高必须大于 0")
    x0, y0, x1, y1 = max(x, 0), max(y, 0), min(x + w, width), min(y + h, height)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"遮蔽框 {x, y, w, h} 完全在画面（{width}x{height}）之外")
    if (x0, y0, x1, y1) != (x, y, x + w, y + h):
        print(f"提示：遮蔽框超出画面，已裁剪为 x={x0} y={y0} w={x1 - x0} h={y1 - y0}")
    return x0, y0, x1 - x0, y1 - y0


def apply_mask(pixels, rect):
    """把像素张量 [T,3,H,W]（取值 [-1,1]）中遮蔽框内的部分变成全黑（-1），原地修改。

    生成视频和真实视频都先经过这一步，再送去提取 latent 和 DINOv2 特征。
    """
    x, y, w, h = rect
    pixels[:, :, y : y + h, x : x + w] = -1.0
    return pixels


def keep_indices(rect, height: int, width: int):
    """计算哪些 DINOv2 patch 和哪些 latent 位置在遮蔽框之外，需要保留。

    判定规则：一个 patch（或 latent 位置）的中心落在遮蔽框内，就丢弃它。
      * DINOv2：patch 网格是 (DINO_HEIGHT//14, DINO_WIDTH//14)，每个 patch 在 DINO 输入图上
        占 14x14 像素；把 patch 中心换算回视频原始分辨率后再判断。
      * latent：网格是 (height//16, width//16)，每个位置对应视频画面上 16x16 像素。
    返回 (dino_keep, latent_keep)：两个一维整数数组，是在"未遮蔽的完整网格"上的展平下标
    （下标 = 行 * 列数 + 列），按从小到大排列。
    """

    def kept(grid_h, grid_w, cell_w, cell_h, scale_x, scale_y):
        rows, cols = np.divmod(np.arange(grid_h * grid_w), grid_w)  # 每个 patch 的行、列
        center_x = (cols + 0.5) * cell_w * scale_x  # 中心点的 x（视频原始分辨率的像素坐标）
        center_y = (rows + 0.5) * cell_h * scale_y
        x, y, w, h = rect
        inside = (center_x >= x) & (center_x < x + w) & (center_y >= y) & (center_y < y + h)
        return np.flatnonzero(~inside)

    dino_keep = kept(
        DINO_HEIGHT // 14, DINO_WIDTH // 14, 14, 14, width / DINO_WIDTH, height / DINO_HEIGHT
    )
    latent_keep = kept(height // 16, width // 16, 16, 16, 1.0, 1.0)
    return dino_keep, latent_keep


# --------------------------------------------------------------------------- 主流程
def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--run-root", required=True, type=Path,
                        help="回退实验的推理输出目录（含 generation/<pass>/slot-*）")
    parser.add_argument("--pass", dest="pass_name", default="ema_self_forcing_nfe4",
                        help="使用哪个 pass 的结果（默认 ema_self_forcing_nfe4）")
    parser.add_argument("--source-root", required=True, type=Path, help="原始测试集根目录")
    parser.add_argument("--source-index", required=True, type=Path, help="小索引 jsonl")
    parser.add_argument("--vae", required=True, type=Path, help="Wan2.2 VAE 权重 .pth 路径")
    parser.add_argument("--dino-path", default="facebook/dinov2-base",
                        help="DINOv2 模型：本地目录（离线可用）或 HF 仓库名")
    parser.add_argument("--out-root", required=True, type=Path, help="特征输出目录")
    parser.add_argument("--frames", type=int, default=597, help="总帧数（与构建样本时一致）")
    parser.add_argument("--turn", type=int, default=300, help="折返点：前多少帧正向（与构建时一致）")
    parser.add_argument("--interior", type=int, default=15,
                        help="VAE 每块编码的 latent 帧数（显存不足时调小）")
    parser.add_argument("--context", type=int, default=3,
                        help="VAE 每块前面额外携带的上下文 latent 帧数")
    parser.add_argument("--dino-batch", type=int, default=8, help="DINOv2 每批帧数")
    parser.add_argument("--skip-dino", action="store_true", help="只提取 latent，跳过 DINOv2")
    parser.add_argument("--skip-latent", action="store_true", help="只提取 DINOv2，跳过 latent")
    parser.add_argument("--no-thumbs", action="store_true", help="不保存缩略图（画热力图时就没有底图）")
    rect_group = parser.add_mutually_exclusive_group()
    rect_group.add_argument("--rect", nargs=4, type=int, metavar=("X", "Y", "W", "H"),
                            help="遮蔽框（像素坐标）：先涂黑，再丢弃框内 patch / latent 位置")
    rect_group.add_argument("--rect-frac", nargs=4, type=float, metavar=("X", "Y", "W", "H"),
                             help="遮蔽框（0 到 1 的比例），含义同 --rect")
    parser.add_argument("--dry-run", action="store_true",
                        help="只检查路径和样本对应关系，不加载模型、不提取特征")
    args = parser.parse_args()

    slots = resolve_slots(args.run_root.resolve(), args.pass_name, args.source_index)
    print(f"共 {len(slots)} 条样本，总帧数 {args.frames}，折返点 {args.turn}")
    for slot_dir, clip_id, row in slots:
        print(f"  {slot_dir.name}: clip {clip_id}  <- {row['shard']}::{row['video_member']}")
    if args.dry_run:
        print("dry-run：样本对应关系检查完毕，未提取特征。")
        return

    import torch

    out_root = args.out_root.resolve()
    out_root.mkdir(parents=True, exist_ok=True)
    device = torch.device("cuda")
    vae, dino = None, None
    if not args.skip_latent:
        from solar.backends.wan22.runtime.components import Wan5BVAE

        vae = Wan5BVAE(args.vae).to(device, dtype=torch.bfloat16)  # 与推理时的 dtype 一致
    if not args.skip_dino:
        dino = load_dino(str(args.dino_path)).to(device)

    # 遮蔽框在模型分辨率（864x480）下的像素坐标；不遮蔽时 rect 为 None
    rect = resolve_rect(args, MODEL_WIDTH, MODEL_HEIGHT)
    if rect is not None:
        dino_keep, latent_keep = keep_indices(rect, MODEL_HEIGHT, MODEL_WIDTH)
        print(f"遮蔽区域 x={rect[0]} y={rect[1]} w={rect[2]} h={rect[3]}："
              f"保留 DINOv2 patch {len(dino_keep)}/{(DINO_HEIGHT // 14) * (DINO_WIDTH // 14)}，"
              f"保留 latent 位置 {len(latent_keep)}/{(MODEL_HEIGHT // 16) * (MODEL_WIDTH // 16)}")

    for slot_dir, clip_id, row in slots:
        target = out_root / clip_id
        target.mkdir(parents=True, exist_ok=True)
        print(f"== {slot_dir.name}  clip {clip_id}")
        generated = decode_pixels((slot_dir / "video.mp4").read_bytes(), args.frames)
        gt = decode_pixels(read_gt_video_bytes(args.source_root, row), args.frames)
        if generated.shape != gt.shape:
            raise SystemExit(f"生成视频与真实视频解码后形状不一致: {generated.shape} vs {gt.shape}")
        if rect is not None:
            # 两段视频涂黑同一块区域；之后 latent / DINOv2 / 缩略图都基于涂黑后的像素
            apply_mask(generated, rect)
            apply_mask(gt, rect)
        for name, pixels in (("generated", generated), ("gt", gt)):
            # 三种特征依次计算，算完立刻释放，任何时刻只多占一份内存
            if vae is not None:
                latents = encode_latents(vae, pixels, interior=args.interior, context=args.context)
                if rect is not None:
                    # [T,48,30,54] -> [T,48,Kz]：只保留遮蔽框之外的位置
                    latents = latents.reshape(latents.shape[0], latents.shape[1], -1)[:, :, latent_keep]
                np.save(target / f"{name}_latent.npy", latents.astype(np.float16))
                print(f"   {name}_latent: {latents.shape}")
                del latents
            if not args.no_thumbs:
                thumbs = thumbnails(pixels, THUMB_HEIGHT, THUMB_WIDTH)
                np.save(target / f"{name}_thumbs.npy", thumbs)
                print(f"   {name}_thumbs: {thumbs.shape}")
                del thumbs
            if dino is not None:
                tokens = dino_tokens(dino, pixels, device=device, batch_size=args.dino_batch)
                if rect is not None:
                    # [T,1705,768] -> [T,K,768]：只保留遮蔽框之外的 patch
                    tokens = tokens[:, dino_keep, :]
                np.save(target / f"{name}_dino_patch.npy", tokens)
                print(f"   {name}_dino_patch: {tokens.shape}")
                del tokens
        if rect is not None:
            np.savez(target / "keep_index.npz", dino=dino_keep, latent=latent_keep)
        (target / "meta.json").write_text(
            json.dumps(
                {
                    "clip_id": clip_id,
                    "slot": slot_dir.name,
                    "pass": args.pass_name,
                    "frames": int(args.frames),
                    "turn": int(args.turn),
                    "dino_model": None if args.skip_dino else str(args.dino_path),
                    "dino_size": [DINO_HEIGHT, DINO_WIDTH],
                    "dino_grid": list(DINO_GRID),  # 分析脚本会把 patch 网格池化成这个区域数
                    "thumb_size": [THUMB_HEIGHT, THUMB_WIDTH],
                    # 遮蔽框（模型分辨率下的像素坐标），没有遮蔽时为 None
                    "mask_rect": None if rect is None else [int(value) for value in rect],
                },
                ensure_ascii=False,
                indent=2,
            ),
            encoding="utf-8",
        )
        del generated, gt
        torch.cuda.empty_cache()
    print(f"特征已保存到: {out_root}")


if __name__ == "__main__":
    main()
