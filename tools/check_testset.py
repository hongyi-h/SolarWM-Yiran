# -*- coding: utf-8 -*-
"""检查 SolarWM 独立测试集能否作为 Wan2.2-5B 推理输入。

用法: python check_testset.py <测试集根目录> [--rows N] [--skip-shard-check]
只依赖标准库和 numpy，不修改测试集里的任何文件。
"""
import argparse
import gzip
import hashlib
import io
import json
import math
import tarfile
from pathlib import Path

import numpy as np

CONVENTION = "authoritative_source_c2w_no_axis_flip"
REQUIRED_FIELDS = ("shard", "shard_size", "video_member",
                  "camera_member", "manifest_member", "fps", "num_frames")
CAMERA_KEYS = ("c2w", "w2c", "vipe_c2w", "vipe_w2c", "relative_w2c")
OUTPUT_PIXEL_FRAMES = 237  # infer_stage2_sgf_81f.yaml 的输出帧数
OUTPUT_FPS = 16.0
# 与 infer_stage2_sgf_81f.yaml 中的相机数值上限保持一致
GUARDS = {"max_camera_abs": 20.0, "max_rel_translation": 20.0}


def read_member(tar, name):
    member = tar.getmember(name)  # 成员不存在时抛 KeyError
    if not member.isfile():
        raise ValueError(f"{name} 不是普通文件")
    return tar.extractfile(member).read()


def check_manifest(manifest, row):
    # 逐项对应 solar/backends/wan22/runtime/data.py 的 _validate_camera_manifest
    problems = []
    cam = manifest.get("camera", {})
    if not isinstance(cam, dict):
        return ["manifest.camera 不是对象"]
    if str(cam.get("convention", "")) != CONVENTION:
        problems.append(f"camera.convention={cam.get('convention')!r}，应为 {CONVENTION!r}")
    if str(cam.get("dtype", "")) != "float32":
        problems.append(f"camera.dtype={cam.get('dtype')!r}，应为 'float32'")
    if cam.get("finite") is not True:
        problems.append("camera.finite 不为 true")
    expected_floats = {"magnitude_audit_seconds": 10.0, **GUARDS}
    for field, expected in expected_floats.items():
        try:
            actual = float(cam.get(field))
        except (TypeError, ValueError):
            problems.append(f"camera.{field}={cam.get(field)!r}，应为数值 {expected}")
            continue
        if actual != expected:
            problems.append(f"camera.{field}={actual}， Wan 配置要求 {expected}")
    shape = cam.get("shape")
    if not isinstance(shape, (list, tuple)) or len(shape) != 3 or list(shape[1:]) != [4, 4]:
        problems.append(f"camera.shape={shape!r}，应为 [T,4,4]")
    index_fps = float(row.get("fps") or 0)
    manifest_fps = float(manifest.get("video", {}).get("fps") or 0)
    if manifest_fps > 0 and index_fps != manifest_fps:
        problems.append(f"索引 fps={index_fps} 与 manifest fps={manifest_fps} 冲突")
    return problems


def shard_sha256(path, cache):
    # 同一个分片只计算一次，1.6 GB 左右的文件需要几秒
    if str(path) not in cache:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for block in iter(lambda: handle.read(1 << 20), b""):
                digest.update(block)
        cache[str(path)] = digest.hexdigest()
    return cache[str(path)]


def check_sample(row, root, cache, digest_cache):
    missing = [name for name in REQUIRED_FIELDS if row.get(name) in (None, "")]
    if missing:
        return [f"索引缺少字段: {missing}"]
    shard_path = root / row["shard"]
    if not shard_path.is_file():
        return [f"shard 未下载: {row['shard']}"]
    problems = []
    if shard_path.stat().st_size != int(row["shard_size"]):
        problems.append("shard 大小与 shard_size 不一致，文件可能没下完")
    expected_sha = str(row.get("shard_sha256") or "").removeprefix("sha256:").lower()
    if not expected_sha:
        problems.append("索引里没有 shard_sha256，无法校验分片内容")
    elif shard_sha256(shard_path, digest_cache) != expected_sha:
        problems.append("分片 SHA256 与索引记录不一致，文件内容损坏，请删除后重新下载")
    if str(shard_path) not in cache:
        cache[str(shard_path)] = tarfile.open(shard_path, "r:")
    tar = cache[str(shard_path)]
    print(f"  分片大小 {shard_path.stat().st_size / 1e9:.2f} GB，SHA256 "
          f"{'一致' if not problems else '见下方问题'}")
    try:
        manifest = json.loads(read_member(tar, row["manifest_member"]))
        camera_bytes = read_member(tar, row["camera_member"])
        read_member(tar, row["video_member"])
    except (KeyError, ValueError, OSError, json.JSONDecodeError) as exc:
        return problems + [f"tar 成员读取失败: {exc!r}"]
    print(f"  视频成员 {row['video_member']}，{tar.getmember(row['video_member']).size / 1e6:.1f} MB")
    problems += check_manifest(manifest, row)

    with np.load(io.BytesIO(camera_bytes), allow_pickle=False) as archive:
        keys = list(archive.files)
        present = [name for name in CAMERA_KEYS if name in keys]
        if not present:
            return problems + [f"相机 npz 里没有已知的相机数组，实际键为 {keys}"]
        array_key = present[0]
        camera = np.asarray(archive[array_key])
    if camera.ndim != 3 or camera.shape[1:] != (4, 4):
        problems.append(f"{array_key} 形状 {list(camera.shape)}，应为 [T,4,4]")
    elif not np.isfinite(camera).all():
        problems.append(f"{array_key} 含非有限值")

    # 237 帧路线要求源素材有足够的视频帧和相机位姿
    needed = 1 + math.ceil((OUTPUT_PIXEL_FRAMES - 1) / OUTPUT_FPS * float(row["fps"]))
    if int(row["num_frames"]) < needed or camera.shape[0] < needed:
        problems.append(f"源素材不足 {needed} 帧（视频 {row['num_frames']} 帧，相机 {camera.shape[0]} 个位姿）")

    caption = row.get("caption") or manifest.get("prompt", {}).get("text", "")
    print(f"  prompt 预览: {str(caption)[:80]}")
    print(f"  源视频 {row['num_frames']} 帧 @ {row['fps']} fps，相机数组 {array_key} {camera.dtype} {list(camera.shape)}")
    return problems


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path, help="测试集根目录（含 indexes/）")
    parser.add_argument("--rows", type=int, default=3, help="检查前 N 条样本")
    parser.add_argument("--skip-shard-check", action="store_true", help="只看索引，不打开 tar")
    args = parser.parse_args()
    root = args.root.resolve()

    with gzip.open(root / "indexes" / "all.jsonl.gz", "rt", encoding="utf-8") as handle:
        rows = [json.loads(line) for line in handle if line.strip()]
    print(f"索引共 {len(rows)} 行")
    print(f"首行字段: {sorted(rows[0])}")

    chosen = rows[: args.rows]
    shards = sorted({row["shard"] for row in chosen if row.get("shard")})
    print(f"\n前 {len(chosen)} 条样本位于 {len(shards)} 个 shard:")
    for name in shards:
        print(f"  {name}")
    print("\n只下载这些 shard:")
    print("  hf download junchaoh-cs/SolarWM-Data_test-set-v1 --repo-type dataset "
          f'--local-dir "{root}" ' + " ".join(f'--include "{name}"' for name in shards))

    failed = 0
    if not args.skip_shard_check:
        cache, digest_cache = {}, {}
        print()
        for index, row in enumerate(chosen, 1):
            problems = check_sample(row, root, cache, digest_cache)
            print(f"[{'通过' if not problems else '有问题'}] 第 {index} 条 "
                  f"sample_id={row.get('sample_id')} key={row.get('key')}")
            for problem in problems:
                print(f"  - {problem}")
            failed += bool(problems)
        for tar in cache.values():
            tar.close()

    # 写出缩小后的索引，推理时通过 data.test_index 指向它
    out_dir = root / "probe"
    out_dir.mkdir(exist_ok=True)
    target = out_dir / "wan-probe.jsonl"
    with target.open("w", encoding="utf-8") as handle:
        for row in chosen:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"\n已写出小索引: {target}")
    print("推理时设置: data.index_root=<probe 目录的绝对路径>, data.test_index=wan-probe.jsonl, "
          f"data.transport.root=<测试集根目录>, validation.sample_count={len(chosen)}")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
