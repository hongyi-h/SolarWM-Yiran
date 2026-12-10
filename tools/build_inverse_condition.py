# -*- coding: utf-8 -*-
"""根据一次正向生成结果，构建"反向视频"的推理 condition（WDS 分片 + 小索引）。

每个正向 slot 生成一条新样本，全部放进同一个 tar 分片：
  * video   : 正向输出 video.mp4 逐帧倒序（无损重编码），第 0 帧即正向最后一帧
  * camera  : 原始样本 c2w 在正向推理所用窗口内倒序
  * prompt  : "The inverse video of: " + 正向 prompt
  * manifest/索引行: 沿用原始样本，改写上述字段，start_frame=0

只依赖标准库、numpy 和 ffmpeg（含 ffprobe），不修改任何已有文件。

用法:
  python tools/build_inverse_condition.py \
    --forward-root <正向输出目录> --pass ema_self_forcing_nfe4 \
    --source-root <原始测试集根目录> --source-index <正向用的小索引 jsonl> \
    --out-root <新数据集根目录（必须不存在）>
"""
import argparse
import io
import json
import shutil
import subprocess
import tarfile
import tempfile
from pathlib import Path

import numpy as np

PREFIX = "The inverse video of: "
SHARD = "wds/inverse/shards/inverse-000000.tar"
INDEX_NAME = "wan-inverse.jsonl"
COLOR_FIELDS = ("pix_fmt", "color_range", "color_space", "color_primaries", "color_transfer")
# 原索引里描述原分片的字段，新分片不沿用（避免留下错误的校验值）
DROPPED_SHARD_FIELDS = (
    "shard_generation",
    "shard_size",
    "shard_md5_b64",
    "shard_digest",
    "shard_crc32c_b64",
    "shard_sha256",
)


def run(command):
    result = subprocess.run(command, capture_output=True, check=False)
    if result.returncode:
        tail = result.stderr.decode("utf-8", errors="replace")[-2000:]
        raise SystemExit(f"命令失败: {command[0]} {command[1]}\n{tail}")
    return result.stdout


def passthrough_args(ffmpeg):
    """Keep every frame as-is; the spelling of the flag changed in ffmpeg 5.1."""
    if "fps_mode" in run([ffmpeg, "-hide_banner", "-h", "full"]).decode("utf-8", "replace"):
        return ["-fps_mode", "passthrough"]
    return ["-vsync", "0"]


def probe(ffmpeg, path):
    """Return the first video stream's layout/color metadata, or None without ffprobe."""
    ffprobe = Path(ffmpeg).with_name("ffprobe" + Path(ffmpeg).suffix)
    if not ffprobe.is_file():
        return None
    payload = run(
        [
            str(ffprobe), "-v", "error", "-select_streams", "v:0", "-show_entries",
            "stream=" + ",".join(("width", "height", *COLOR_FIELDS)),
            "-of", "json", str(path),
        ]
    )
    return json.loads(payload)["streams"][0]


def decode(ffmpeg, passthrough, path, filters, *, pix_fmt, frames=None, small=False):
    # 16x9 keeps every frame comparable without ~200 MB of full-resolution pixels.
    if small:
        filters = [*filters, "scale=16:9"]
    command = [ffmpeg, "-hide_banner", "-loglevel", "error", "-i", str(path)]
    if filters:
        command += ["-vf", ",".join(filters)]
    command += passthrough
    if frames is not None:
        command += ["-frames:v", str(frames)]
    command += ["-f", "rawvideo", "-pix_fmt", pix_fmt, "-"]
    return run(command)


def reverse_video(ffmpeg, passthrough, source, target, *, fps):
    """Losslessly reverse a clip and prove frame-for-frame equality."""
    setpts = f"setpts=N/({fps:g}*TB)"
    run(
        [
            ffmpeg, "-hide_banner", "-loglevel", "error", "-y", "-i", str(source),
            "-vf", f"reverse,{setpts}", *passthrough, "-an",
            "-c:v", "libx264", "-preset", "veryfast", "-qp", "0",
            "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(target),
        ]
    )
    expected = decode(
        ffmpeg, passthrough, source, ["reverse", setpts], pix_fmt="gray", small=True
    )
    actual = decode(ffmpeg, passthrough, target, [], pix_fmt="gray", small=True)
    if len(expected) != len(actual) or expected != actual:
        raise SystemExit(f"倒序视频与原视频逐帧不一致（非无损）: {source}")
    return len(actual) // (16 * 9)


# --- 与 solar/backends/wan22/runtime/data.py 相同的 float32 运算顺序 ---
def invert_se3(matrices):
    result = np.zeros_like(matrices)
    rotation_t = np.swapaxes(matrices[:, :3, :3], -1, -2)
    result[:, :3, :3] = rotation_t
    result[:, :3, 3] = -np.einsum("tij,tj->ti", rotation_t, matrices[:, :3, 3])
    result[:, 3, 3] = 1
    return result


def relative_c2w_fp32(c2w):
    w2c = invert_se3(c2w)
    absolute_to_relative = np.eye(4, dtype=np.float32) @ w2c[0]
    relative = np.empty_like(c2w)
    relative[0] = np.eye(4, dtype=np.float32)
    for index in range(1, c2w.shape[0]):
        relative[index] = absolute_to_relative @ c2w[index]
    return relative


def viewmats_of(c2w_window):
    """Mirror build_camera_tokens: pick latent-aligned poses, rebase, invert."""
    latent_pixel = latent_aligned_pixel_indices(len(c2w_window))
    return invert_se3(relative_c2w_fp32(np.asarray(c2w_window[latent_pixel], dtype=np.float32)))


def latent_aligned_pixel_indices(pixel_frames):
    if pixel_frames < 1 or (pixel_frames - 1) % 4:
        raise SystemExit(f"像素帧数必须是 1+4*(L-1)，实际 {pixel_frames}")
    latent_frames = 1 + (pixel_frames - 1) // 4
    return np.asarray([0, *(1 + 4 * index for index in range(latent_frames - 1))])


def guard_report(viewmats, *, fps, max_camera_abs, max_rel_translation):
    """Reproduce CameraGuards.apply over the first ten seconds of the clip."""
    audit_pixels = max(1, int(np.ceil(fps * 10.0)))
    latent_pixel = latent_aligned_pixel_indices(len(viewmats) * 4 - 3)
    audit_latents = max(
        1, min(int(np.searchsorted(latent_pixel, audit_pixels, side="left")), len(viewmats))
    )
    prefix = invert_se3(viewmats[:audit_latents])
    translation = float(np.linalg.norm(prefix[:, :3, 3], axis=-1).max())
    absolute = float(np.abs(prefix).max())
    problems = []
    if translation > max_rel_translation:
        problems.append(f"相对位移 {translation:.3f} 超过上限 {max_rel_translation}")
    if absolute > max_camera_abs:
        problems.append(f"矩阵绝对值 {absolute:.3f} 超过上限 {max_camera_abs}")
    return audit_latents, translation, absolute, problems


def read_member(tar, name):
    member = tar.getmember(name)
    if not member.isfile():
        raise SystemExit(f"tar 成员不是普通文件: {name}")
    return tar.extractfile(member).read()


def add_bytes(tar, name, payload):
    info = tarfile.TarInfo(name)
    info.size = len(payload)
    info.mtime = 0
    info.mode = 0o644
    tar.addfile(info, io.BytesIO(payload))


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")


def build_entry(ffmpeg, passthrough, slot_dir, pass_name, source_root, rows_by_key, scratch, prompts):
    output = json.loads((slot_dir / "manifest.json").read_text(encoding="utf-8"))
    condition = json.loads((slot_dir / "condition.json").read_text(encoding="utf-8"))
    case = output["case"]
    key = case["metadata"]["key"]
    source_row = rows_by_key.get(key)
    if source_row is None:
        raise SystemExit(f"{slot_dir.name}: 原始索引里找不到 key={key!r}")
    if source_row.get("sample_id") != case["sample_id"]:
        raise SystemExit(f"{slot_dir.name}: sample_id 与原始索引不一致")

    prompt = case["prompt"]
    if (slot_dir / "condition_prompt.txt").read_text(encoding="utf-8") != prompt:
        raise SystemExit(f"{slot_dir.name}: condition_prompt.txt 与 case.prompt 不一致")

    # --- 读取原始样本成员 ---
    with tarfile.open(source_root / source_row["shard"], "r:") as tar:
        source_manifest = json.loads(read_member(tar, source_row["manifest_member"]))
        source_camera = read_member(tar, source_row["camera_member"])
        intrinsics_member = (
            source_row.get("intrinsics_member") or source_manifest.get("members", {}).get("intrinsics")
        )
        source_intrinsics = read_member(tar, intrinsics_member) if intrinsics_member else None

    clip_id = source_manifest["clip_id"]
    if prompts:
        # 自定义 prompt：按 clip id 给出完整文本，用于描述倒序后的运动
        if clip_id not in prompts:
            raise SystemExit(f"{slot_dir.name}: prompts 文件里缺少 clip {clip_id!r}")
        new_prompt = " ".join(str(prompts[clip_id]).split())
        prompt_mode = "custom"
    else:
        new_prompt = PREFIX + prompt
        prompt_mode = "prefix"

    # --- 相机：先重建正向相机并与已保存的 condition 对账 ---
    start_frame = int(case["start_frame"])
    frame_last = int(case["metadata"]["source_frame_last"])
    pixel_frames = int(case["metadata"]["source_pixel_frames"])
    if frame_last - start_frame + 1 != pixel_frames:
        raise SystemExit(f"{slot_dir.name}: 源窗口长度与 source_pixel_frames 不一致")
    with np.load(io.BytesIO(source_camera)) as archive:
        source_c2w = np.asarray(archive["c2w"], dtype=np.float32)
    window = np.ascontiguousarray(source_c2w[start_frame : frame_last + 1])
    frame_sequence_length = int(condition["camera"]["frame_sequence_length"])
    with np.load(slot_dir / "condition_camera.npz") as archive:
        if "viewmats" not in archive.files:
            raise SystemExit(f"{slot_dir.name}: condition_camera.npz 没有 viewmats，无法自检")
        saved = archive["viewmats"].reshape(-1, frame_sequence_length, 4, 4)[:, 0]
    forward = viewmats_of(window)
    if forward.shape != saved.shape or not np.allclose(forward, saved, rtol=1e-4, atol=1e-5):
        raise SystemExit(
            f"{slot_dir.name}: 由原始 c2w 重建的正向相机与保存的 condition_camera.npz 不一致，"
            "停止构建（说明对相机约定的理解有误）"
        )

    inverse = np.ascontiguousarray(window[::-1], dtype=np.float32)
    inverse_viewmats = viewmats_of(inverse)
    if not np.allclose(inverse_viewmats[0], np.eye(4), atol=1e-5):
        raise SystemExit(f"{slot_dir.name}: 反向相机首帧不是单位阵")
    fps = float(source_manifest["video"]["fps"])
    audit_latents, translation, absolute, problems = guard_report(
        inverse_viewmats,
        fps=fps,
        max_camera_abs=float(source_manifest["camera"]["max_camera_abs"]),
        max_rel_translation=float(source_manifest["camera"]["max_rel_translation"]),
    )

    # --- 视频：无损倒序，并验证第 0 帧就是正向最后一帧 ---
    video_path = slot_dir / "video.mp4"
    source_info = probe(ffmpeg, video_path)
    # 输出 manifest 的 shape 为 [1, T, 3, H, W]
    height, width = int(output["shape"][3]), int(output["shape"][4])
    if source_info and (source_info["width"], source_info["height"]) != (width, height):
        raise SystemExit(f"{slot_dir.name}: video.mp4 分辨率与输出 manifest 不一致")
    reversed_path = Path(scratch) / f"{slot_dir.name}.mp4"
    setpts = f"setpts=N/({fps:g}*TB)"
    frames = reverse_video(ffmpeg, passthrough, video_path, reversed_path, fps=fps)
    if frames != pixel_frames:
        raise SystemExit(f"{slot_dir.name}: 倒序后 {frames} 帧，期望 {pixel_frames}")
    last_forward = decode(
        ffmpeg, passthrough, video_path, ["reverse", setpts], pix_fmt="rgb24", frames=1
    )
    first_inverse = decode(ffmpeg, passthrough, reversed_path, [], pix_fmt="rgb24", frames=1)
    if last_forward != first_inverse:
        raise SystemExit(f"{slot_dir.name}: 反向视频第 0 帧与正向视频最后一帧不一致")
    reversed_info = probe(ffmpeg, reversed_path)
    if source_info and reversed_info and any(
        str(source_info.get(name)) != str(reversed_info.get(name)) for name in COLOR_FIELDS
    ):
        raise SystemExit(
            f"{slot_dir.name}: 反向视频的颜色标记与原视频不一致: "
            f"{ {name: reversed_info.get(name) for name in COLOR_FIELDS} }"
        )

    # --- 新样本命名与成员 ---
    clip_id = source_manifest["clip_id"]
    dataset = str(case["metadata"].get("dataset") or source_row.get("dataset") or "clip")
    new_key = f"{dataset}_inverse__{clip_id}"
    new_sample_id = f"INVERSE/{dataset}/{clip_id}"
    members = {
        "camera": f"{new_key}.camera.npz",
        "manifest": f"{new_key}.manifest.json",
        "video": f"{new_key}.video.mp4",
    }
    if source_intrinsics is not None:
        members["intrinsics"] = f"{new_key}.intrinsics.npy"

    manifest = json.loads(json.dumps(source_manifest))
    manifest["key"] = new_key
    manifest["sample_id"] = new_sample_id
    manifest["prompt"] = {"text": new_prompt}
    manifest["video"] = {
        "fps": fps,
        "height": height,
        "num_frames": pixel_frames,
        "width": width,
    }
    manifest["camera"] = dict(manifest["camera"])
    manifest["camera"]["shape"] = [pixel_frames, 4, 4]
    manifest["camera"]["finite"] = bool(np.isfinite(inverse).all())
    manifest["members"] = members
    manifest["inverse_of"] = {
        "forward_pass": pass_name,
        "forward_sample_id": case["sample_id"],
        "forward_slot": slot_dir.name,
        "forward_start_frame": start_frame,
        "prompt_mode": prompt_mode,
        **({"prompt_prefix": PREFIX} if prompt_mode == "prefix" else {}),
    }

    row = dict(source_row)
    for name in DROPPED_SHARD_FIELDS:
        row.pop(name, None)
    row.update(
        {
            "sample_id": new_sample_id,
            "key": new_key,
            "shard": SHARD,
            "video_member": members["video"],
            "camera_member": members["camera"],
            "manifest_member": members["manifest"],
            "fps": manifest["video"]["fps"],
            "num_frames": pixel_frames,
            "width": width,
            "height": height,
            "caption": new_prompt,
            "start_frame": 0,
        }
    )
    if source_intrinsics is not None:
        row["intrinsics_member"] = members["intrinsics"]
    else:
        row.pop("intrinsics_member", None)
    if "manifest" in row:
        row["manifest"] = manifest
    report = {
        "slot": slot_dir.name,
        "forward_sample_id": case["sample_id"],
        "prompt": new_prompt,
        "audit_latents": audit_latents,
        "max_rel_translation": translation,
        "max_camera_abs": absolute,
        "problems": problems,
        "frames": frames,
        "width": width,
        "height": height,
    }
    return row, manifest, inverse, source_intrinsics, reversed_path, report


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--forward-root", required=True, type=Path,
                        help="正向推理输出目录（含 generation/<pass>/slot-*）")
    parser.add_argument("--pass", dest="pass_name", default="ema_self_forcing_nfe4",
                        help="使用哪个 pass 的生成结果（默认 ema_self_forcing_nfe4）")
    parser.add_argument("--source-root", required=True, type=Path,
                        help="原始测试集根目录（推理时的 data.transport.root）")
    parser.add_argument("--source-index", required=True, type=Path,
                        help="正向推理用的小索引 jsonl（如 probe/wan-probe.jsonl）")
    parser.add_argument("--out-root", required=True, type=Path,
                        help="新建的反向样本数据集根目录（必须不存在）")
    parser.add_argument("--prompts-file", type=Path,
                        help="自定义 prompt 的 JSON（{clip_id: 完整 prompt}）；不给则用前缀拼接")
    parser.add_argument("--ffmpeg", default=shutil.which("ffmpeg"),
                        help="ffmpeg 路径（默认从 PATH 查找）")
    args = parser.parse_args()

    forward_root = args.forward_root.resolve()
    source_root = args.source_root.resolve()
    out_root = args.out_root.resolve()
    if out_root.exists():
        raise SystemExit(f"输出目录已存在，为避免覆盖请先删除或换名: {out_root}")
    if not args.ffmpeg:
        raise SystemExit("找不到 ffmpeg，请用 --ffmpeg 指定或安装 ffmpeg")
    ffmpeg = str(Path(args.ffmpeg))
    passthrough = passthrough_args(ffmpeg)
    prompts = None
    if args.prompts_file is not None:
        prompts = json.loads(args.prompts_file.read_text(encoding="utf-8-sig"))
        if not isinstance(prompts, dict):
            raise SystemExit("--prompts-file 必须是 {clip_id: prompt} 形式的 JSON 对象")
    if not args.source_index.is_file():
        raise SystemExit(f"找不到源索引: {args.source_index}")

    pass_dir = forward_root / "generation" / args.pass_name
    slot_dirs = sorted(path for path in pass_dir.glob("slot-*") if path.is_dir())
    if not slot_dirs:
        raise SystemExit(f"找不到任何 slot: {pass_dir}")

    rows_by_key = {}
    with args.source_index.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                row = json.loads(line)
                rows_by_key[row["key"]] = row

    with tempfile.TemporaryDirectory(prefix="solarwm-inverse-") as scratch:
        entries = [
            build_entry(
                ffmpeg, passthrough, slot_dir, args.pass_name, source_root, rows_by_key, scratch,
                prompts,
            )
            for slot_dir in slot_dirs
        ]

        failures = [entry[5] for entry in entries if entry[5]["problems"]]
        if failures:
            details = "\n".join(
                f"  {report['slot']}: {'; '.join(report['problems'])}" for report in failures
            )
            raise SystemExit(
                "反向相机未通过推理时的前 10 秒幅值检查，直接推理会被跳过：\n" + details
                + "\n（可调大 data.max_rel_translation / data.max_camera_abs，但需确认仍在训练分布内）"
            )

        shard_path = out_root / SHARD
        shard_path.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(shard_path, "w") as tar:
            for row, manifest, inverse, source_intrinsics, reversed_path, _ in entries:
                members = manifest["members"]
                add_bytes(tar, members["manifest"], json_bytes(manifest))
                with open(reversed_path, "rb") as handle:
                    add_bytes(tar, members["video"], handle.read())
                buffer = io.BytesIO()
                np.savez(buffer, c2w=inverse)
                add_bytes(tar, members["camera"], buffer.getvalue())
                if "intrinsics" in members:
                    add_bytes(tar, members["intrinsics"], source_intrinsics)
        shard_size = shard_path.stat().st_size
        index_path = out_root / "probe" / INDEX_NAME
        index_path.parent.mkdir(parents=True, exist_ok=True)
        with index_path.open("w", encoding="utf-8", newline="\n") as handle:
            for entry in entries:
                # 运行时会用 shard_size 校验本地分片，所以必须在分片写完后再写入索引
                entry[0]["shard_size"] = shard_size
                handle.write(json.dumps(entry[0], ensure_ascii=False) + "\n")

    print("反向 condition 已构建：")
    print(f"  分片: {shard_path} ({shard_path.stat().st_size / 1e6:.1f} MB, "
          f"{len(entries)} 条样本)")
    for row, manifest, _, _, _, report in entries:
        print(f"  {row['sample_id']}  <- {report['forward_sample_id']} ({report['slot']})")
        print(f"    prompt: {row['caption'][:110]}{'...' if len(row['caption']) > 110 else ''}")
        print(f"    视频 {report['frames']} 帧 {report['width']}x{report['height']} @ "
              f"{row['fps']:g}fps，相机 c2w [{row['num_frames']},4,4] float32")
        print(f"    前 10 秒相机幅值: 相对位移 {report['max_rel_translation']:.3f}, "
              f"矩阵绝对值 {report['max_camera_abs']:.3f}")
    print(f"  索引: {index_path}")
    print("\n推理时设置：")
    print(f"  data.transport.root={out_root}")
    print(f"  data.index_root={index_path.parent}")
    print(f"  data.test_index={INDEX_NAME}")


if __name__ == "__main__":
    main()
