#!/usr/bin/env python3
"""
parse_drone_srt.py

Parse DJI-style SRT telemetry and export to CSV.

Input format (example):

1
00:00:00,000 --> 00:00:00,016
<font size="28">FrameCnt: 1, DiffTime: 16ms
2025-10-17 15:11:13.595
[iso: 100] [shutter: 1/1250.0] [fnum: 2.8] [ev: 0] [ct: 5086] [color_md : default] [focal_len: 24.00]
[latitude: 52.29132] [longitude: -110.40558] [rel_alt: 14.400 abs_alt: 792.628] </font>

Output CSV columns:
    srt_index, t_ms_srt, drone_datetime, latitude, longitude, rel_alt, abs_alt
"""

import argparse
import csv
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import List, Optional


@dataclass
class TelemetrySample:
    srt_index: int  # 1, 2, 3, ...
    t_ms_srt: int  # start time of the SRT block, in ms from video start
    drone_datetime: str  # ISO string from the SRT (UTC or local, depending on drone)
    latitude: float
    longitude: float
    rel_alt: float
    abs_alt: float
    focal_len: float  # 35mm-equivalent focal length in mm (e.g. 24.0 for DJI Mavic 3)
    fnum: float       # aperture f-number (e.g. 2.8)


TIME_RE = re.compile(r"(\d{2}):(\d{2}):(\d{2}),(\d{3})")

# Matches:
# [latitude: 52.29132] [longitude: -110.40558] [rel_alt: 14.400 abs_alt: 792.628]
LATLON_ALT_RE = re.compile(
    r"\[latitude:\s*([-0-9\.]+)\]\s*"
    r"\[longitude:\s*([-0-9\.]+)\]\s*"
    r"\[rel_alt:\s*([-0-9\.]+)\s*abs_alt:\s*([-0-9\.]+)\]"
)

# Matches: [focal_len: 24.00]  and  [fnum: 2.8]
FOCAL_LEN_RE = re.compile(r"\[focal_len:\s*([-0-9\.]+)\]")
FNUM_RE = re.compile(r"\[fnum:\s*([-0-9\.]+)\]")


def parse_srt_time_to_ms(time_str: str) -> int:
    """
    Convert 'HH:MM:SS,mmm' to milliseconds.
    """
    m = TIME_RE.match(time_str.strip())
    if not m:
        raise ValueError(f"Invalid SRT time format: {time_str!r}")
    h, mi, s, ms = map(int, m.groups())
    return ((h * 3600) + (mi * 60) + s) * 1000 + ms


def parse_drone_datetime(dt_str: str) -> Optional[str]:
    """
    Parse 'YYYY-MM-DD HH:MM:SS.mmm' into ISO 8601 string.
    Returns original string if parsing fails.
    """
    dt_str = dt_str.strip()
    if not dt_str:
        return None
    try:
        dt = datetime.fromisoformat(dt_str)
        return dt.isoformat()
    except Exception:
        # Fallback: return original
        return dt_str


def parse_srt_file(srt_path: Path) -> List[TelemetrySample]:
    """
    Parse the DJI-style SRT file and return a list of TelemetrySample.
    """
    with srt_path.open("r", encoding="utf-8") as f:
        lines = [line.rstrip("\n") for line in f]

    samples: List[TelemetrySample] = []
    i = 0
    n = len(lines)

    while i < n:
        line = lines[i].strip()

        # Skip blank lines
        if not line:
            i += 1
            continue

        # Expect index line (e.g., "1", "2", ...)
        if not line.isdigit():
            i += 1
            continue

        srt_index = int(line)
        i += 1
        if i >= n:
            break

        # Time line: "HH:MM:SS,mmm --> HH:MM:SS,mmm"
        time_line = lines[i].strip()
        i += 1
        if "-->" not in time_line:
            # malformed block; skip to next
            continue

        start_str = time_line.split("-->")[0].strip()
        t_ms_srt = parse_srt_time_to_ms(start_str)

        # Next line: <font ... >FrameCnt...
        if i >= n:
            break
        font_line = lines[i].strip()
        i += 1

        # Next line: drone datetime
        if i >= n:
            break
        dt_line = lines[i].strip()
        i += 1
        drone_dt_iso = parse_drone_datetime(dt_line)

        # Next line: telemetry (may be split across lines on some drones, but your
        # sample shows everything on one line after the datetime).
        if i >= n:
            break
        tel_line = lines[i].strip()
        i += 1

        # In some files, there may be a second line with more telemetry
        # (e.g. the latitude/longitude on a new line). If needed, you can
        # uncomment this to concatenate the next non-empty line that still
        # looks like telemetry:
        #
        # if i < n and "[" in lines[i]:
        #     tel_line = tel_line + " " + lines[i].strip()
        #     i += 1

        # Extract lat/lon/alt
        m = LATLON_ALT_RE.search(tel_line)
        if not m:
            # No GPS data in this block; skip
            continue

        lat = float(m.group(1))
        lon = float(m.group(2))
        rel_alt = float(m.group(3))
        abs_alt = float(m.group(4))

        mf = FOCAL_LEN_RE.search(tel_line)
        focal_len = float(mf.group(1)) if mf else 0.0

        mn = FNUM_RE.search(tel_line)
        fnum = float(mn.group(1)) if mn else 0.0

        samples.append(
            TelemetrySample(
                srt_index=srt_index,
                t_ms_srt=t_ms_srt,
                drone_datetime=drone_dt_iso or "",
                latitude=lat,
                longitude=lon,
                rel_alt=rel_alt,
                abs_alt=abs_alt,
                focal_len=focal_len,
                fnum=fnum,
            )
        )

    return samples


def write_csv(samples: List[TelemetrySample], out_path: Path) -> None:
    """
    Write telemetry samples to CSV.
    """
    fieldnames = [
        "srt_index",
        "t_ms_srt",
        "drone_datetime",
        "latitude",
        "longitude",
        "rel_alt",
        "abs_alt",
        "focal_len",
        "fnum",
    ]
    with out_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for s in samples:
            writer.writerow(
                {
                    "srt_index": s.srt_index,
                    "t_ms_srt": s.t_ms_srt,
                    "drone_datetime": s.drone_datetime,
                    "latitude": s.latitude,
                    "longitude": s.longitude,
                    "rel_alt": s.rel_alt,
                    "abs_alt": s.abs_alt,
                    "focal_len": s.focal_len,
                    "fnum": s.fnum,
                }
            )


def main():
    parser = argparse.ArgumentParser(
        description="Parse DJI-style drone SRT telemetry to CSV."
    )
    parser.add_argument("srt", type=Path, help="Input .srt file")
    parser.add_argument(
        "-o",
        "--out",
        type=Path,
        default=None,
        help="Output CSV path (default: <srt_basename>_telemetry.csv)",
    )

    args = parser.parse_args()
    srt_path: Path = args.srt
    if not srt_path.is_file():
        raise SystemExit(f"SRT file not found: {srt_path}")

    out_path: Path = (
        args.out
        if args.out is not None
        else srt_path.with_suffix("").with_name(srt_path.stem + "_telemetry.csv")
    )

    samples = parse_srt_file(srt_path)
    if not samples:
        raise SystemExit("No telemetry samples parsed; check SRT format and regex.")

    write_csv(samples, out_path)
    print(f"Parsed {len(samples)} samples → {out_path}")


if __name__ == "__main__":
    main()
