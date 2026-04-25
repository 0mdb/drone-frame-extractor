#!/usr/bin/env python3
"""
check_overlap.py

Post-extraction quality checker for photogrammetry datasets.
Reads dataset_geotags.csv and reports frame-to-frame distance, estimated GSD,
and frontal overlap percentage.

Usage:
    python check_overlap.py dataset_geotags.csv
    python check_overlap.py photogrammetry_dataset/dataset_geotags.csv --sensor-width 17.3
"""

import argparse
import csv
import math
import sys
from pathlib import Path
from typing import List, Optional

from extract_frames import haversine_m


def estimated_gsd(altitude_m: float, focal_len_mm: float, sensor_width_mm: float,
                  image_width_px: int) -> float:
    """Ground sampling distance in metres/pixel.

    GSD = (altitude * sensor_width) / (focal_length * image_width)
    """
    if focal_len_mm <= 0 or image_width_px <= 0:
        return 0.0
    return (altitude_m * sensor_width_mm) / (focal_len_mm * image_width_px)


def ground_footprint_m(altitude_m: float, hfov_deg: float) -> float:
    """Ground footprint width in metres from altitude and horizontal FOV."""
    return 2.0 * altitude_m * math.tan(math.radians(hfov_deg / 2.0))


def frontal_overlap_pct(distance_m: float, footprint_m: float) -> float:
    """Frontal overlap percentage given frame spacing and ground footprint."""
    if footprint_m <= 0:
        return 0.0
    return max(0.0, (1.0 - distance_m / footprint_m)) * 100.0


def grade(overlap_pct: float) -> str:
    if overlap_pct >= 70.0:
        return "PASS"
    elif overlap_pct >= 50.0:
        return "MARGINAL"
    else:
        return "FAIL"


def main():
    ap = argparse.ArgumentParser(description="Check photogrammetry dataset overlap quality.")
    ap.add_argument("geotags_csv", type=Path, help="Path to dataset_geotags.csv")
    ap.add_argument("--sensor-width", type=float, default=17.3,
                    help="Sensor width in mm (default: 17.3 for DJI Mavic 3 4/3 CMOS)")
    ap.add_argument("--focal-len", type=float, default=12.0,
                    help="Actual focal length in mm (default: 12.0 for Mavic 3 = 24mm equiv / 2x crop)")
    ap.add_argument("--image-width", type=int, default=3840,
                    help="Image width in pixels (default: 3840 for 4K)")
    ap.add_argument("--hfov", type=float, default=84.0,
                    help="Horizontal field of view in degrees (default: 84 for DJI Mavic 3)")
    args = ap.parse_args()

    if not args.geotags_csv.exists():
        sys.exit(f"ERROR: {args.geotags_csv} not found")

    rows: List[dict] = []
    with args.geotags_csv.open("r", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            rows.append(row)

    if len(rows) < 2:
        print(f"Only {len(rows)} frame(s) — need at least 2 for overlap analysis.")
        return

    # Group by video source for per-segment analysis
    segments: dict = {}
    for row in rows:
        src = row.get("video_source", "unknown")
        segments.setdefault(src, []).append(row)

    total_pass = 0
    total_marginal = 0
    total_fail = 0
    all_distances: List[float] = []
    all_overlaps: List[float] = []

    for src, seg_rows in segments.items():
        print(f"\n{'='*60}")
        print(f"Segment: {src}  ({len(seg_rows)} frames)")
        print(f"{'='*60}")
        print(f"{'Pair':<30} {'Dist(m)':>8} {'Alt(m)':>8} {'GSD(cm)':>8} {'Overlap%':>9} {'Grade':>8}")
        print(f"{'-'*30} {'-'*8} {'-'*8} {'-'*8} {'-'*9} {'-'*8}")

        seg_pass = seg_marginal = seg_fail = 0
        for i in range(1, len(seg_rows)):
            prev, curr = seg_rows[i - 1], seg_rows[i]
            lat1, lon1 = float(prev["latitude"]), float(prev["longitude"])
            lat2, lon2 = float(curr["latitude"]), float(curr["longitude"])
            alt = float(curr.get("rel_alt", curr.get("abs_alt", 15.0)))

            dist = haversine_m(lat1, lon1, lat2, lon2)
            gsd = estimated_gsd(alt, args.focal_len, args.sensor_width, args.image_width)
            footprint = ground_footprint_m(alt, args.hfov)
            overlap = frontal_overlap_pct(dist, footprint)
            g = grade(overlap)

            pair = f"{prev['filename']} → {curr['filename']}"
            if len(pair) > 30:
                pair = f"...{pair[-27:]}"
            print(f"{pair:<30} {dist:>8.2f} {alt:>8.1f} {gsd*100:>8.2f} {overlap:>8.1f}% {g:>8}")

            all_distances.append(dist)
            all_overlaps.append(overlap)
            if g == "PASS":
                seg_pass += 1
            elif g == "MARGINAL":
                seg_marginal += 1
            else:
                seg_fail += 1

        total_pass += seg_pass
        total_marginal += seg_marginal
        total_fail += seg_fail
        print(f"\n  Segment: {seg_pass} PASS, {seg_marginal} MARGINAL, {seg_fail} FAIL")

    # Cross-segment gaps (last frame of one video → first frame of next)
    seg_keys = list(segments.keys())
    if len(seg_keys) > 1:
        print(f"\n{'='*60}")
        print("Cross-segment gaps")
        print(f"{'='*60}")
        for i in range(1, len(seg_keys)):
            prev_seg = segments[seg_keys[i - 1]]
            curr_seg = segments[seg_keys[i]]
            if prev_seg and curr_seg:
                lat1 = float(prev_seg[-1]["latitude"])
                lon1 = float(prev_seg[-1]["longitude"])
                lat2 = float(curr_seg[0]["latitude"])
                lon2 = float(curr_seg[0]["longitude"])
                gap = haversine_m(lat1, lon1, lat2, lon2)
                print(f"  {seg_keys[i-1]} → {seg_keys[i]}: {gap:.1f}m gap")

    # Flag sparse areas by GPS coordinates
    if total_fail > 0:
        fail_coords = []
        for src, seg_rows in segments.items():
            for i in range(1, len(seg_rows)):
                prev, curr = seg_rows[i - 1], seg_rows[i]
                lat1, lon1 = float(prev["latitude"]), float(prev["longitude"])
                lat2, lon2 = float(curr["latitude"]), float(curr["longitude"])
                alt = float(curr.get("rel_alt", curr.get("abs_alt", 15.0)))
                dist = haversine_m(lat1, lon1, lat2, lon2)
                footprint = ground_footprint_m(alt, args.hfov)
                overlap = frontal_overlap_pct(dist, footprint)
                if overlap < 50.0:
                    mid_lat = (lat1 + lat2) / 2
                    mid_lon = (lon1 + lon2) / 2
                    fail_coords.append((mid_lat, mid_lon, dist, overlap, src))
        if fail_coords:
            print(f"\n{'='*60}")
            print("SPARSE AREAS (FAIL pair midpoints)")
            print(f"{'='*60}")
            for lat, lon, dist, ovl, src in fail_coords:
                print(f"  ({lat:.5f}, {lon:.5f})  dist={dist:.1f}m  overlap={ovl:.1f}%  [{src}]")

    # Summary
    n_pairs = len(all_distances)
    print(f"\n{'='*60}")
    print("OVERLAP SUMMARY")
    print(f"{'='*60}")
    print(f"  Total frames:   {len(rows)}")
    print(f"  Total pairs:    {n_pairs}")
    print(f"  PASS (≥70%):    {total_pass}")
    print(f"  MARGINAL (50-70%): {total_marginal}")
    print(f"  FAIL (<50%):    {total_fail}")
    if all_distances:
        print(f"  Distance: min={min(all_distances):.1f}m  max={max(all_distances):.1f}m  "
              f"avg={sum(all_distances)/len(all_distances):.1f}m")
    if all_overlaps:
        print(f"  Overlap:  min={min(all_overlaps):.1f}%  max={max(all_overlaps):.1f}%  "
              f"avg={sum(all_overlaps)/len(all_overlaps):.1f}%")

    if total_fail > 0:
        print(f"\n  WARNING: {total_fail} frame pairs have <50% overlap — reconstruction may have gaps.")
        print("  Consider: --interval-sec 0.5 (2fps) or re-fly problem areas.")
    elif total_marginal > n_pairs * 0.2:
        print(f"\n  NOTE: {total_marginal} pairs are marginal — reconstruction should work but may be sparse.")
    else:
        print(f"\n  Dataset overlap quality: GOOD")


if __name__ == "__main__":
    main()
