#!/usr/bin/env python3
"""
run_pipeline.py

Batch pipeline: parse SRT telemetry + extract geotagged JPEG frames from
all DJI drone videos in a flyover directory.

Usage:
    python run_pipeline.py --flyover /path/to/dji/footage --out photogrammetry_dataset

This will:
  1. Find all DJI_*.MP4 files that have a matching .SRT file
  2. Parse each SRT → <stem>_telemetry.csv  (skips if already exists)
  3. Extract frames → photogrammetry_dataset/<prefix>_f*.jpg  with GPS EXIF
  4. Print a summary and ODM run command

Videos are processed in parallel (one worker per video, capped at CPU count).
Use --workers 1 for sequential processing.

Typical output:
    ~120–180 frames per 3-minute video × 6 videos = 400–700 frames total
    (after blur ≥ 150 and sim ≤ 0.98 filtering)
"""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path


PIPELINE_DIR = Path(__file__).parent


def process_video(
    python: str,
    parse_script: Path,
    extract_script: Path,
    mp4: Path,
    srt: Path,
    telemetry_csv: Path,
    skip_existing_telemetry: bool,
    out: Path,
    prefix: str,
    interval_sec: float,
    blur_thresh: float,
    blur_floor: float,
    sim_thresh: float,
    min_distance_m: float,
    jpeg_quality: int,
    score_scale: float,
    gpu_decode: bool,
) -> tuple:
    """Parse SRT + extract frames for one video. Captures output. Returns (stem, status, n, log)."""
    stem = mp4.stem
    log_parts = []

    # Step 1: Parse SRT → telemetry CSV
    if skip_existing_telemetry and telemetry_csv.exists():
        log_parts.append(f"[{stem}] Telemetry CSV exists, skipping SRT parse.")
    else:
        r = subprocess.run(
            [python, str(parse_script), str(srt), "-o", str(telemetry_csv)],
            capture_output=True, text=True, cwd=str(PIPELINE_DIR),
        )
        if r.stdout.strip():
            log_parts.append(r.stdout.strip())
        if r.stderr.strip():
            log_parts.append(r.stderr.strip())
        if r.returncode != 0:
            return stem, "SRT_PARSE_FAILED", 0, "\n".join(filter(None, log_parts))

    # Step 2: Extract frames
    extract_cmd = [
        python, str(extract_script),
        "--video", str(mp4),
        "--telemetry", str(telemetry_csv),
        "--out", str(out),
        "--prefix", prefix,
        "--interval-sec", str(interval_sec),
        "--blur-thresh", str(blur_thresh),
        "--blur-floor", str(blur_floor),
        "--sim-thresh", str(sim_thresh),
        "--min-distance-m", str(min_distance_m),
        "--jpeg-quality", str(jpeg_quality),
        "--score-scale", str(score_scale),
        "--start-idx", "0",
    ]
    if not gpu_decode:
        extract_cmd.append("--no-gpu-decode")
    r = subprocess.run(extract_cmd, capture_output=True, text=True, cwd=str(PIPELINE_DIR))
    if r.stdout.strip():
        log_parts.append(r.stdout.strip())
    if r.stderr.strip():
        log_parts.append(r.stderr.strip())
    if r.returncode != 0:
        return stem, "EXTRACT_FAILED", 0, "\n".join(filter(None, log_parts))

    n = len(list((out / "images").glob(f"{prefix}_f*.jpg")))
    return stem, "OK", n, "\n".join(filter(None, log_parts))


def main():
    ap = argparse.ArgumentParser(
        description="Batch SRT-parse + frame-extract pipeline for DJI drone footage."
    )
    ap.add_argument(
        "--flyover", type=Path, required=True,
        help="Directory containing DJI_*.MP4 + .SRT files"
    )
    ap.add_argument(
        "--out", type=Path, default=Path("photogrammetry_dataset"),
        help="Output directory for geotagged JPEGs and CSV metadata (default: photogrammetry_dataset)"
    )
    ap.add_argument(
        "--interval-sec", type=float, default=1.0,
        help="Seconds between extracted frames (default: 1.0 = 1 fps)"
    )
    ap.add_argument(
        "--blur-thresh", type=float, default=150.0,
        help="Minimum Laplacian blur score to accept a frame (default: 150)"
    )
    ap.add_argument(
        "--blur-floor", type=float, default=50.0,
        help="Fallback blur threshold for gap filling (default: 50.0). "
             "Set equal to --blur-thresh to disable fallback."
    )
    ap.add_argument(
        "--sim-thresh", type=float, default=0.98,
        help="Secondary filter: max HSV histogram similarity (default: 0.98). "
             "Runs after distance check."
    )
    ap.add_argument(
        "--min-distance-m", type=float, default=3.0,
        help="Primary filter: min GPS distance to previous accepted frame in metres "
             "(default: 3.0). Set to 0 to disable."
    )
    ap.add_argument(
        "--jpeg-quality", type=int, default=95,
        help="JPEG output quality 1-100 (default: 95)"
    )
    ap.add_argument(
        "--telemetry-dir", type=Path, default=None,
        help="Directory to write telemetry CSVs (default: --out)"
    )
    ap.add_argument(
        "--skip-existing-telemetry", action="store_true", default=True,
        help="Skip SRT parsing if telemetry CSV already exists (default: True)"
    )
    ap.add_argument(
        "--no-skip-existing-telemetry", dest="skip_existing_telemetry", action="store_false",
        help="Re-parse SRT even if telemetry CSV already exists"
    )
    ap.add_argument(
        "--workers", type=int, default=0,
        help="Number of parallel video workers (default: 0 = one per video, capped at CPU count). "
             "Use --workers 1 for sequential processing."
    )
    ap.add_argument(
        "--score-scale", type=float, default=0.25,
        help="Resize factor before blur/hist scoring (default: 0.25 = 960×540 from 4K). "
             "Lower = faster; 1.0 = full resolution. Does not affect JPEG output quality."
    )
    ap.add_argument(
        "--gpu-decode", action=argparse.BooleanOptionalAction, default=True,
        help="Use system ffmpeg NVDEC for video decode (default: True). "
             "Use --no-gpu-decode for CPU-only OpenCV decode."
    )
    ap.add_argument(
        "--check-overlap", action=argparse.BooleanOptionalAction, default=True,
        help="Run overlap quality check after extraction (default: True). "
             "Use --no-check-overlap to skip."
    )
    args = ap.parse_args()

    flyover: Path = args.flyover.resolve()
    out: Path = args.out.resolve()
    telemetry_dir: Path = (args.telemetry_dir or out).resolve()

    if not flyover.is_dir():
        sys.exit(f"ERROR: --flyover directory not found: {flyover}")

    out.mkdir(parents=True, exist_ok=True)
    telemetry_dir.mkdir(parents=True, exist_ok=True)

    # Discover all MP4 files that have a matching SRT
    mp4_files = sorted(flyover.glob("DJI_*.MP4"))
    paired = []
    skipped_no_srt = []
    for mp4 in mp4_files:
        srt = mp4.with_suffix(".SRT")
        if srt.is_file():
            paired.append((mp4, srt))
        else:
            skipped_no_srt.append(mp4)

    if not paired:
        sys.exit(f"ERROR: No DJI_*.MP4 files with matching .SRT found in {flyover}")

    print(f"\nFound {len(paired)} video(s) with SRT telemetry:")
    for mp4, srt in paired:
        print(f"  {mp4.name}  +  {srt.name}")
    if skipped_no_srt:
        print(f"\nSkipped (no matching SRT): {[f.name for f in skipped_no_srt]}")

    python = sys.executable
    parse_script = PIPELINE_DIR / "parse_drone_srt.py"
    extract_script = PIPELINE_DIR / "extract_frames.py"

    max_workers = args.workers if args.workers > 0 else min(len(paired), os.cpu_count() or 4)
    print(f"\nProcessing {len(paired)} video(s) with {max_workers} parallel worker(s)...")

    # Submit all videos; print output as each completes (as_completed order)
    results_by_stem: dict = {}
    futures_to_stem: dict = {}

    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        for mp4, srt in paired:
            stem = mp4.stem
            digits = "".join(c for c in stem if c.isdigit())
            prefix = digits if digits else stem
            telemetry_csv = telemetry_dir / f"{stem}_telemetry.csv"

            fut = executor.submit(
                process_video,
                python, parse_script, extract_script,
                mp4, srt, telemetry_csv,
                args.skip_existing_telemetry,
                out, prefix,
                args.interval_sec, args.blur_thresh, args.blur_floor, args.sim_thresh, args.min_distance_m,
                args.jpeg_quality, args.score_scale, args.gpu_decode,
            )
            futures_to_stem[fut] = stem

        for fut in as_completed(futures_to_stem):
            stem = futures_to_stem[fut]
            try:
                stem, status, n, log = fut.result()
            except Exception as exc:
                status, n, log = "ERROR", 0, str(exc)
            print(f"\n{'='*60}")
            print(f"[{stem}] {status}  ({n} frames)")
            print(f"{'='*60}")
            if log:
                print(log)
            results_by_stem[stem] = (status, n)

    # Summary in original video order
    total_frames = sum(n for _, n in results_by_stem.values())
    results = [(stem, *results_by_stem.get(stem, ("MISSING", 0))) for stem, _ in paired]

    print(f"\n{'='*60}")
    print("PIPELINE SUMMARY")
    print(f"{'='*60}")
    print(f"{'Video':<20} {'Status':<20} {'Frames':>8}")
    print(f"{'-'*20} {'-'*20} {'-'*8}")
    for stem, status, n in results:
        print(f"{str(stem):<20} {status:<20} {n:>8}")
    print(f"{'-'*20} {'-'*20} {'-'*8}")
    print(f"{'TOTAL':<20} {'':<20} {total_frames:>8}")

    print(f"\nOutput directory: {out}")
    print(f"Total geotagged frames: {total_frames}")

    # Run overlap quality check
    geotags_csv = out / "dataset_geotags.csv"
    if total_frames > 0 and args.check_overlap and geotags_csv.exists():
        print()
        check_script = PIPELINE_DIR / "check_overlap.py"
        if check_script.exists():
            subprocess.run(
                [python, str(check_script), str(geotags_csv)],
                cwd=str(PIPELINE_DIR),
            )

    if total_frames > 0:
        print(f"\n{'='*60}")
        print("NEXT STEP: Run OpenDroneMap (ODM)")
        print(f"{'='*60}")
        print("Install Docker if needed: https://docs.docker.com/get-docker/")
        print()
        print("Run ODM on the dataset:")
        print(f"""
  docker run -ti --rm \\
    -v {out}:/datasets/code \\
    opendronemap/odm \\
    --feature-quality ultra \\
    --min-num-features 10000 \\
    --mesh-size 300000 \\
    --pc-quality high \\
    --ignore-gsd \\
    --rolling-shutter \\
    --dtm \\
    --dsm
""")
        print("  NOTE: --rolling-shutter corrects for CMOS rolling shutter distortion")
        print("  (DJI Mavic 3 standard uses rolling shutter). If readout time is known,")
        print("  add: --rolling-shutter-readout <ms>")
        print()
        print("Outputs:")
        print(f"  Point cloud : {out}/odm_pointcloud/cloud.laz")
        print(f"  3D mesh     : {out}/odm_texturing/odm_textured_model.obj")
        print(f"  Orthophoto  : {out}/odm_orthophoto/odm_orthophoto.tif")
        print(f"  DTM/DSM     : {out}/odm_dem/")
        print()
        print("View point cloud in CloudCompare (free): https://cloudcompare.org/")
        print("Import to CAD: use .las or .laz → Fusion 360 / AutoCAD / Trimble RealWorks")


if __name__ == "__main__":
    main()
