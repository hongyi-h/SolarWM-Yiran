"""把视频里的一个长方形区域涂成全黑，并把结果另存为新视频。

用途：生成视频之后、提取特征之前做预处理。例如把画面中央的人物所在区域涂黑，
这样后续提取特征时，人物朝向、姿态等信息就不会进入特征。

用法示例（单个视频）：

    python tools/mask_video_region.py \
        --input /workspace/solarwm-outputs/wan5-597-backtrack/generation/ema_self_forcing_nfe4/slot-000000/video.mp4 \
        --output /workspace/solarwm-outputs/wan5-597-backtrack-masked/generation/ema_self_forcing_nfe4/slot-000000/video.mp4 \
        --rect 312 140 240 260

用法示例（批量：--input 是目录时，会递归查找其中所有名为 video.mp4 的视频，
输出目录保持同样的相对路径）：

    python tools/mask_video_region.py \
        --input /workspace/solarwm-outputs/wan5-597-backtrack \
        --output /workspace/solarwm-outputs/wan5-597-backtrack-masked \
        --rect 312 140 240 260

--rect 的四个数依次是 遮蔽框左上角的 x、y 和宽度 w、高度 h，单位是像素，
坐标系以视频原始分辨率为准（SolarWM 生成视频是 864x480），原点在左上角。
如果更习惯用比例，可以用 --rect-frac 0.36 0.29 0.28 0.54，四个数都在 0 到 1 之间，
分别表示 x / 宽、y / 高、w / 宽、h / 高。

常用参数：
    --preview-frame 299   额外导出遮蔽后的第 299 帧（PNG），用来确认遮蔽框是否盖住了人物
    --ffmpeg /path/ffmpeg 指定 ffmpeg 的路径，默认使用 PATH 里的 ffmpeg

注意：
    * 输入视频不会被修改，结果总是写到 --output 指定的新文件。
    * 视频按无损方式重新编码，帧率保持不变，不包含音轨。
"""

from __future__ import annotations

import argparse
import shutil
import subprocess
import sys
from pathlib import Path

VIDEO_NAME = "video.mp4"
# 无损编码参数：qp 0 表示不量化，像素格式保持 yuv420p（与生成视频一致，避免转成 yuv444 后体积变大）。
ENCODE_ARGS = ("-c:v", "libx264", "-preset", "fast", "-qp", "0", "-pix_fmt", "yuv420p", "-an", "-movflags", "+faststart")


def find_ffmpeg(explicit: str | None) -> str:
    """定位 ffmpeg：优先用 --ffmpeg 指定的路径，其次用 PATH 里的。"""
    candidate = explicit or "ffmpeg"
    resolved = shutil.which(candidate)
    if resolved is None:
        resolved = candidate if Path(candidate).is_file() else None
    if resolved is None:
        raise SystemExit(
            f"找不到 ffmpeg（{candidate}）。请先安装 ffmpeg，或用 --ffmpeg 指定它的路径。"
        )
    return str(resolved)


def probe_size(ffmpeg: str, video: Path) -> tuple[int, int]:
    """读取视频的宽和高。

    做法：用 ffmpeg 把第一帧解成原始 RGB 数据输出到管道，再用文件头（ffmpeg 的原始
    视频输出不带宽高信息）之外的方式拿宽高。这里改用 ffprobe 最稳妥；没有 ffprobe 时，
    退回到让 ffmpeg 打印流信息并从中解析。
    """
    ffprobe = str(Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix))
    if shutil.which(ffprobe) or Path(ffprobe).is_file():
        result = subprocess.run(
            [ffprobe, "-v", "error", "-select_streams", "v:0",
             "-show_entries", "stream=width,height", "-of", "csv=p=0", str(video)],
            capture_output=True, text=True, check=False,
        )
        if result.returncode == 0 and result.stdout.strip():
            width, height = result.stdout.strip().splitlines()[0].split(",")[:2]
            return int(width), int(height)
    # 没有 ffprobe：从 ffmpeg 的输出里解析 "480x840" 这样的分辨率字样。
    result = subprocess.run([ffmpeg, "-i", str(video)], capture_output=True, text=True, check=False)
    for line in (result.stderr or "").splitlines():
        if "Video:" not in line:
            continue
        for token in line.replace(",", " ").split():
            if "x" in token:
                parts = token.split("x")
                if len(parts) == 2 and parts[0].isdigit() and parts[1].isdigit():
                    return int(parts[0]), int(parts[1])
    raise SystemExit(f"无法读取视频分辨率: {video}")


def resolve_rect(args: argparse.Namespace, width: int, height: int) -> tuple[int, int, int, int]:
    """把命令行给的遮蔽框换算成像素坐标，并裁剪到画面范围内。"""
    if args.rect_frac is not None:
        fx, fy, fw, fh = (float(value) for value in args.rect_frac)
        if any(value < 0 for value in (fx, fy, fw, fh)) or any(value > 1 for value in (fx, fy, fw, fh)):
            raise SystemExit("--rect-frac 的四个数都必须在 0 到 1 之间")
        x, y, w, h = int(round(fx * width)), int(round(fy * height)), int(round(fw * width)), int(round(fh * height))
    else:
        x, y, w, h = (int(value) for value in args.rect)
    if w <= 0 or h <= 0:
        raise SystemExit("遮蔽框的宽和高必须大于 0")
    # 裁剪到画面内；如果完全在画面外，直接报错而不是生成一个没有变化的视频。
    x0, y0 = max(x, 0), max(y, 0)
    x1, y1 = min(x + w, width), min(y + h, height)
    if x1 <= x0 or y1 <= y0:
        raise SystemExit(f"遮蔽框 {x, y, w, h} 完全在画面（{width}x{height}）之外")
    if (x0, y0, x1, y1) != (x, y, x + w, y + h):
        print(f"提示：遮蔽框超出画面，已裁剪为 x={x0} y={y0} w={x1 - x0} h={y1 - y0}")
    return x0, y0, x1 - x0, y1 - y0


def drawbox(x: int, y: int, w: int, h: int) -> str:
    # t=fill 表示实心填充；颜色 0x000000 即纯黑。
    return f"drawbox=x={x}:y={y}:w={w}:h={h}:color=0x000000:t=fill"


def mask_video(ffmpeg: str, source: Path, target: Path, rect: tuple[int, int, int, int], preview_frame: int | None) -> None:
    """把 source 的遮蔽版写到 target；可选再导出一帧 PNG 预览。"""
    target.parent.mkdir(parents=True, exist_ok=True)
    video_filter = drawbox(*rect)
    # -y：允许覆盖同名输出文件（输入文件不会被改动）
    subprocess.run(
        [ffmpeg, "-y", "-v", "error", "-i", str(source), "-vf", video_filter, *ENCODE_ARGS, str(target)],
        check=True,
    )
    if preview_frame is not None:
        preview = target.with_name(f"{target.stem}_preview_frame{preview_frame}.png")
        subprocess.run(
            [ffmpeg, "-y", "-v", "error", "-i", str(source), "-vf", video_filter,
             "-frames:v", "1", str(preview)],
            check=True,
        )
        print(f"    预览帧: {preview}")
    print(f"    已保存: {target}")


def collect_videos(input_path: Path) -> list[Path]:
    """输入是文件就用它；是目录就递归找出其中所有 video.mp4。"""
    if input_path.is_file():
        return [input_path]
    videos = sorted(input_path.rglob(VIDEO_NAME))
    if not videos:
        raise SystemExit(f"在 {input_path} 下没有找到 {VIDEO_NAME}")
    return videos


def main() -> None:
    parser = argparse.ArgumentParser(description="把视频中的长方形区域涂黑并另存")
    parser.add_argument("--input", required=True, type=Path, help="输入视频，或包含多个视频的目录")
    parser.add_argument("--output", required=True, type=Path, help="输出视频；批量时为输出目录")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--rect", nargs=4, type=int, metavar=("X", "Y", "W", "H"), help="遮蔽框，像素坐标")
    group.add_argument("--rect-frac", nargs=4, type=float, metavar=("X", "Y", "W", "H"), help="遮蔽框，0 到 1 的比例")
    parser.add_argument("--preview-frame", type=int, default=None, help="额外导出遮蔽后的第几帧为 PNG")
    parser.add_argument("--ffmpeg", default=None, help="ffmpeg 的路径，默认用 PATH 里的")
    args = parser.parse_args()

    ffmpeg = find_ffmpeg(args.ffmpeg)
    videos = collect_videos(args.input)
    single = args.input.is_file()
    print(f"共 {len(videos)} 个视频")

    for index, source in enumerate(videos):
        if single:
            target = args.output
        else:
            target = args.output / source.relative_to(args.input)
        if target.resolve() == source.resolve():
            raise SystemExit("输出文件不能和输入文件相同，请换一个输出路径")
        width, height = probe_size(ffmpeg, source)
        rect = resolve_rect(args, width, height)
        print(f"[{index + 1}/{len(videos)}] {source}")
        print(f"    分辨率 {width}x{height}，遮蔽区域 x={rect[0]} y={rect[1]} w={rect[2]} h={rect[3]}")
        mask_video(ffmpeg, source, target, rect, args.preview_frame)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    main()
