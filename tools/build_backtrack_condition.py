# -*- coding: utf-8 -*-
"""构建"先正向、后原路回退"的相机轨迹样本，用于一次性连续推理。

每条新样本来自原始测试集样本，保持：
  * 首帧条件 = 原始视频第 0 帧（直接复用原视频成员）
  * prompt    = 原始 prompt
只把相机 c2w 换成拼接轨迹：
  第 0..turn-1 帧      原始相机 c2w[0..turn-1]（正向）
  第 turn..frames-1 帧 原始相机倒序 c2w[turn-2], c2w[turn-3], ...（原路回退）

只依赖标准库和 numpy，不修改任何已有文件。

用法:
  python tools/build_backtrack_condition.py \
    --source-root <原始测试集根目录> --source-index <小索引 jsonl> \
    --out-root <新数据集根目录（必须不存在）> [--frames 597 --turn 300]
"""
import argparse
import io
import json
import tarfile
from pathlib import Path

import numpy as np

from build_inverse_condition import (
    DROPPED_SHARD_FIELDS,
    add_bytes,
    guard_report,
    json_bytes,
    read_member,
    viewmats_of,
)

SHARD = "wds/backtrack/shards/backtrack-000000.tar"
INDEX_NAME = "wan-backtrack.jsonl"


def valid_frames_near(count):
    latents = [value for value in range(21, 4 * count) if value % 3 == 0]
    return [1 + 4 * (value - 1) for value in latents if abs(1 + 4 * (value - 1) - count) <= 8]


def stitch_track(c2w, *, frames, turn):
    """Forward along the source poses, then retrace them backward."""
    latents = 1 + (frames - 1) // 4
    if frames < 1 or (frames - 1) % 4 or latents % 3 or latents < 21:
        raise SystemExit(
            f"总帧数必须是 1+4*(L-1) 且 L 为 3 的倍数、L>=21，实际 {frames}；"
            f"附近可用: {valid_frames_near(frames)}"
        )
    if turn < 2 or turn >= frames:
        raise SystemExit(f"折返点必须在 [2, 总帧数-1] 内，实际 {turn}")
    if turn > len(c2w):
        raise SystemExit(f"原始相机只有 {len(c2w)} 帧，不够取前 {turn} 帧")
    backtrack = frames - turn
    first_backtrack = 2 * turn - 1 - frames  # 回退段最后落到的原始索引
    if first_backtrack < 0:
        raise SystemExit(
            f"回退 {backtrack} 帧会超出起始位姿（需要 {backtrack} <= {turn - 1}），"
            "请减小 --frames 或增大 --turn"
        )
    forward = np.asarray(c2w[:turn], dtype=np.float32)
    backward = np.asarray(c2w[first_backtrack : turn - 1][::-1], dtype=np.float32)
    track = np.ascontiguousarray(np.concatenate([forward, backward]))
    # 自检：回退段第 j 帧的位姿必须等于原始第 2*turn-2-j 帧
    for index in range(turn, frames):
        if not np.array_equal(track[index], np.asarray(c2w[2 * turn - 2 - index], dtype=np.float32)):
            raise SystemExit(f"相机拼接自检失败于第 {index} 帧")
    return track


def build_sample(source_tar, source_row, *, frames, turn):
    source_manifest = json.loads(read_member(source_tar, source_row["manifest_member"]))
    with np.load(io.BytesIO(read_member(source_tar, source_row["camera_member"]))) as archive:
        source_c2w = np.asarray(archive["c2w"], dtype=np.float32)
    track = stitch_track(source_c2w, frames=frames, turn=turn)

    fps = float(source_manifest["video"]["fps"])
    camera_manifest = dict(source_manifest["camera"])
    camera_manifest["shape"] = [int(track.shape[0]), 4, 4]
    camera_manifest["finite"] = bool(np.isfinite(track).all())
    audit_latents, translation, absolute, problems = guard_report(
        viewmats_of(track),
        fps=fps,
        max_camera_abs=float(camera_manifest["max_camera_abs"]),
        max_rel_translation=float(camera_manifest["max_rel_translation"]),
    )
    if problems:
        raise SystemExit(
            f"{source_row['key']}: 相机未通过前 10 秒幅值检查: {'; '.join(problems)}"
        )

    clip_id = source_manifest["clip_id"]
    dataset = str(source_row.get("dataset") or "clip")
    key = f"{dataset}_backtrack__{clip_id}"
    members = {
        "camera": f"{key}.camera.npz",
        "manifest": f"{key}.manifest.json",
        "video": f"{key}.video.mp4",
    }
    source_intrinsics_member = (
        source_row.get("intrinsics_member") or source_manifest.get("members", {}).get("intrinsics")
    )
    if source_intrinsics_member:
        members["intrinsics"] = f"{key}.intrinsics.npy"

    manifest = json.loads(json.dumps(source_manifest))
    manifest["key"] = key
    manifest["sample_id"] = f"BACKTRACK/{dataset}/{clip_id}"
    manifest["video"] = dict(manifest["video"])
    manifest["video"]["num_frames"] = int(track.shape[0])
    manifest["camera"] = camera_manifest
    manifest["members"] = members
    manifest["backtrack_of"] = {
        "source_key": source_row["key"],
        "source_sample_id": source_manifest.get("sample_id"),
        "turn_frame": int(turn),
        "frames": int(track.shape[0]),
    }

    row = dict(source_row)
    for name in DROPPED_SHARD_FIELDS:
        row.pop(name, None)
    row.update(
        {
            "sample_id": manifest["sample_id"],
            "key": key,
            "shard": SHARD,
            "video_member": members["video"],
            "camera_member": members["camera"],
            "manifest_member": members["manifest"],
            "num_frames": int(track.shape[0]),
            "start_frame": 0,
        }
    )
    if "intrinsics" in members:
        row["intrinsics_member"] = members["intrinsics"]
    else:
        row.pop("intrinsics_member", None)
    if "manifest" in row:
        row["manifest"] = manifest

    positions = track[:, :3, 3]
    steps = np.linalg.norm(np.diff(positions, axis=0), axis=-1)
    report = {
        "sample_id": manifest["sample_id"],
        "caption": str(row.get("caption") or manifest["prompt"]["text"]),
        "forward_path": float(steps[: turn - 1].sum()),
        "backtrack_path": float(steps[turn - 1 :].sum()),
        "end_pose_index": 2 * turn - 1 - frames,
        "audit_latents": audit_latents,
        "max_rel_translation": translation,
        "max_camera_abs": absolute,
    }
    return row, manifest, track, source_intrinsics_member, report


def copy_member(tar, source_tar, source_name, target_name):
    member = source_tar.getmember(source_name)
    if not member.isfile():
        raise SystemExit(f"tar 成员不是普通文件: {source_name}")
    info = tarfile.TarInfo(target_name)
    info.size = member.size
    info.mtime = 0
    info.mode = 0o644
    tar.addfile(info, source_tar.extractfile(member))


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--source-root", required=True, type=Path,
                        help="原始测试集根目录（推理时的 data.transport.root）")
    parser.add_argument("--source-index", required=True, type=Path,
                        help="小索引 jsonl（如 probe/wan-probe.jsonl），其中每一行都会被处理")
    parser.add_argument("--out-root", required=True, type=Path,
                        help="新建数据集根目录（必须不存在）")
    parser.add_argument("--frames", type=int, default=597,
                        help="总帧数，必须是 1+4*(L-1) 且 L 为 3 的倍数（默认 597）")
    parser.add_argument("--turn", type=int, default=300,
                        help="折返点：前多少帧正向（默认 300），其余帧原路回退")
    args = parser.parse_args()

    source_root = args.source_root.resolve()
    out_root = args.out_root.resolve()
    if out_root.exists():
        raise SystemExit(f"输出目录已存在，为避免覆盖请先删除或换名: {out_root}")
    if not args.source_index.is_file():
        raise SystemExit(f"找不到源索引: {args.source_index}")

    source_rows = []
    with args.source_index.open("r", encoding="utf-8") as handle:
        for line in handle:
            if line.strip():
                source_rows.append(json.loads(line))
    if not source_rows:
        raise SystemExit(f"索引里没有样本: {args.source_index}")

    shard_path = out_root / SHARD
    shard_path.parent.mkdir(parents=True, exist_ok=True)
    rows, reports = [], []
    with tarfile.open(shard_path, "w") as tar:
        for source_row in source_rows:
            source_shard = source_root / source_row["shard"]
            with tarfile.open(source_shard, "r:") as source_tar:
                row, manifest, track, intrinsics, report = build_sample(
                    source_tar, source_row, frames=args.frames, turn=args.turn
                )
                members = manifest["members"]
                add_bytes(tar, members["manifest"], json_bytes(manifest))
                buffer = io.BytesIO()
                np.savez(buffer, c2w=track)
                add_bytes(tar, members["camera"], buffer.getvalue())
                copy_member(tar, source_tar, source_row["video_member"], members["video"])
                if intrinsics:
                    copy_member(tar, source_tar, intrinsics, members["intrinsics"])
            rows.append(row)
            reports.append(report)

    shard_size = shard_path.stat().st_size
    index_path = out_root / "probe" / INDEX_NAME
    index_path.parent.mkdir(parents=True, exist_ok=True)
    with index_path.open("w", encoding="utf-8", newline="\n") as handle:
        # 运行时会用 shard_size 校验本地分片，所以必须在分片写完后再写入索引
        for row in rows:
            handle.write(json.dumps({**row, "shard_size": shard_size}, ensure_ascii=False) + "\n")

    print(f"拼接相机轨迹样本已构建（总 {args.frames} 帧，前 {args.turn} 帧正向，"
          f"后 {args.frames - args.turn} 帧原路回退）：")
    print(f"  分片: {shard_path} ({shard_size / 1e9:.2f} GB, {len(rows)} 条样本)")
    for report in reports:
        print(f"  {report['sample_id']}")
        print(f"    prompt: {report['caption'][:100]}{'...' if len(report['caption']) > 100 else ''}")
        print(f"    相机路径长度: 正向 {report['forward_path']:.2f}，回退 {report['backtrack_path']:.2f}；"
              f"回退段结束于原始第 {report['end_pose_index']} 帧的位姿")
        print(f"    前 10 秒相机幅值: 相对位移 {report['max_rel_translation']:.3f}, "
              f"矩阵绝对值 {report['max_camera_abs']:.3f}")
    print(f"  索引: {index_path}")
    print("\n推理时设置：")
    print(f"  data.transport.root={out_root}")
    print(f"  data.index_root={index_path.parent}")
    print(f"  data.test_index={INDEX_NAME}")
    print(f"  validation.fixed_plan_pixel_frames={args.frames}")
    print(f"  每个 pass 的 rollout_latent_frames={1 + (args.frames - 1) // 4}")


if __name__ == "__main__":
    main()
