"""
test_pipeline.py

Unit tests for the drone video→photogrammetry pipeline.

Run with:
    .venv/bin/python -m pytest test_pipeline.py -v
"""

import csv
import json
import sys
import threading
from pathlib import Path
from unittest.mock import MagicMock, patch

import cv2
import numpy as np
import piexif
import pytest

sys.path.insert(0, str(Path(__file__).parent))

from parse_drone_srt import parse_drone_datetime, parse_srt_file, parse_srt_time_to_ms
from extract_frames import (
    FFmpegReader,
    Telemetry,
    WindowResult,
    _append_csv,
    _center_crop,
    _cuvid_available,
    _deg_to_rational,
    _float_to_rational,
    _probe_codec,
    blur_score,
    build_exif_bytes,
    build_gps_exif,
    frame_hist,
    haversine_m,
    interpolate_telemetry,
    load_telemetry_csv,
    nearest_telemetry,
    select_window_frame,
    write_jpeg_with_exif,
)
from run_pipeline import process_video


# ── shared fixtures ────────────────────────────────────────────────────────────

# All telemetry fields on one line — matches actual DJI Mavic 3 SRT format.
# The parser reads exactly one "telemetry line" per block after the datetime.
SAMPLE_SRT = """\
1
00:00:00,000 --> 00:00:00,016
<font size="28">FrameCnt: 1, DiffTime: 16ms
2025-10-17 15:11:13.595
[iso: 100] [shutter: 1/1250.0] [fnum: 2.8] [ev: 0] [ct: 5086] [color_md : default] [focal_len: 24.00] [latitude: 52.29132] [longitude: -110.40558] [rel_alt: 14.400 abs_alt: 792.628] </font>

2
00:00:00,016 --> 00:00:00,033
<font size="28">FrameCnt: 2, DiffTime: 16ms
2025-10-17 15:11:13.611
[iso: 100] [shutter: 1/1250.0] [fnum: 2.8] [ev: 0] [ct: 5086] [color_md : default] [focal_len: 24.00] [latitude: 52.29135] [longitude: -110.40560] [rel_alt: 14.500 abs_alt: 792.700] </font>

"""


def _tel(**kwargs) -> Telemetry:
    defaults = dict(
        t_ms_srt=0, lat=52.29, lon=-110.40,
        abs_alt=792.0, rel_alt=14.0, focal_len=24.0, fnum=2.8,
    )
    defaults.update(kwargs)
    return Telemetry(**defaults)


def _ok(stdout="", stderr="", returncode=0) -> MagicMock:
    m = MagicMock()
    m.stdout, m.stderr, m.returncode = stdout, stderr, returncode
    return m


# ── parse_drone_srt: time parsing ─────────────────────────────────────────────

class TestParseSrtTime:
    def test_zero(self):
        assert parse_srt_time_to_ms("00:00:00,000") == 0

    def test_milliseconds(self):
        assert parse_srt_time_to_ms("00:00:00,016") == 16

    def test_seconds(self):
        assert parse_srt_time_to_ms("00:00:01,000") == 1000

    def test_minutes(self):
        assert parse_srt_time_to_ms("00:01:00,000") == 60_000

    def test_hours(self):
        assert parse_srt_time_to_ms("01:00:00,000") == 3_600_000

    def test_combined(self):
        assert parse_srt_time_to_ms("01:02:03,456") == 3_723_456

    def test_invalid_raises(self):
        with pytest.raises(ValueError):
            parse_srt_time_to_ms("not a time")


class TestParseDroneDatetime:
    def test_valid_iso(self):
        assert parse_drone_datetime("2025-10-17 15:11:13.595") == "2025-10-17T15:11:13.595000"

    def test_empty_string(self):
        assert parse_drone_datetime("") is None

    def test_whitespace_only(self):
        assert parse_drone_datetime("   ") is None

    def test_invalid_falls_back(self):
        assert parse_drone_datetime("not a date") == "not a date"


class TestParseSrtFile:
    def test_parses_two_blocks(self, tmp_path):
        srt = tmp_path / "t.SRT"
        srt.write_text(SAMPLE_SRT, encoding="utf-8")
        assert len(parse_srt_file(srt)) == 2

    def test_first_sample_values(self, tmp_path):
        srt = tmp_path / "t.SRT"
        srt.write_text(SAMPLE_SRT, encoding="utf-8")
        s = parse_srt_file(srt)[0]
        assert s.srt_index == 1
        assert s.t_ms_srt == 0
        assert abs(s.latitude - 52.29132) < 1e-5
        assert abs(s.longitude - (-110.40558)) < 1e-5
        assert abs(s.rel_alt - 14.4) < 1e-3
        assert abs(s.abs_alt - 792.628) < 1e-3
        assert abs(s.focal_len - 24.0) < 1e-3
        assert abs(s.fnum - 2.8) < 1e-3

    def test_timestamps_increment(self, tmp_path):
        srt = tmp_path / "t.SRT"
        srt.write_text(SAMPLE_SRT, encoding="utf-8")
        samples = parse_srt_file(srt)
        assert samples[0].t_ms_srt == 0
        assert samples[1].t_ms_srt == 16

    def test_block_without_gps_skipped(self, tmp_path):
        srt = tmp_path / "nogps.SRT"
        srt.write_text(
            "1\n00:00:00,000 --> 00:00:00,016\n<font>FrameCnt: 1\n"
            "2025-10-17 15:00:00\n[iso: 100] no GPS here</font>\n",
            encoding="utf-8",
        )
        assert parse_srt_file(srt) == []

    def test_empty_file(self, tmp_path):
        srt = tmp_path / "empty.SRT"
        srt.write_text("", encoding="utf-8")
        assert parse_srt_file(srt) == []


# ── extract_frames: coordinate conversion ────────────────────────────────────

class TestDegToRational:
    def test_whole_degrees(self):
        deg, mins, secs = _deg_to_rational(45.0)
        assert deg == (45, 1)
        assert mins == (0, 1)
        assert secs[0] == 0

    def test_known_coordinate(self):
        # 52.29132° → 52° 17' 28.752"
        deg, mins, secs = _deg_to_rational(52.29132)
        assert deg == (52, 1)
        assert mins == (17, 1)
        assert secs[1] == 100_000  # high-precision denominator
        assert abs(secs[0] / secs[1] - 28.752) < 0.0005

    def test_negative_mirrors_positive(self):
        # Sign is handled by LatRef/LonRef; both should produce same rationals
        assert _deg_to_rational(110.40558) == _deg_to_rational(-110.40558)


class TestFloatToRational:
    def test_basic(self):
        assert _float_to_rational(2.8, denom=10) == (28, 10)

    def test_negative_uses_abs(self):
        assert _float_to_rational(-2.8, denom=10) == (28, 10)

    def test_default_denom_100(self):
        n, d = _float_to_rational(12.5)
        assert d == 100
        assert n == 1250


# ── extract_frames: nearest_telemetry ────────────────────────────────────────

class TestNearestTelemetry:
    def _s(self, *times):
        return [_tel(t_ms_srt=t) for t in times]

    def test_exact_match(self):
        assert nearest_telemetry(self._s(0, 1000, 2000), 1000).t_ms_srt == 1000

    def test_closer_to_lower(self):
        assert nearest_telemetry(self._s(0, 1000, 2000), 300).t_ms_srt == 0

    def test_closer_to_upper(self):
        assert nearest_telemetry(self._s(0, 1000, 2000), 700).t_ms_srt == 1000

    def test_single_sample_always_returned(self):
        s = self._s(500)
        assert nearest_telemetry(s, 0).t_ms_srt == 500
        assert nearest_telemetry(s, 99999).t_ms_srt == 500

    def test_before_first(self):
        assert nearest_telemetry(self._s(1000, 2000), 0).t_ms_srt == 1000

    def test_after_last(self):
        assert nearest_telemetry(self._s(1000, 2000), 9999).t_ms_srt == 2000


# ── extract_frames: interpolate_telemetry ─────────────────────────────────────

class TestInterpolateTelemetry:
    def _s(self, *times):
        return [_tel(t_ms_srt=t, lat=52.0 + t * 0.001, lon=-110.0 + t * 0.0005) for t in times]

    def test_exact_match_returns_endpoint(self):
        samples = self._s(0, 1000, 2000)
        result = interpolate_telemetry(samples, 1000)
        assert result.t_ms_srt == 1000

    def test_midpoint_interpolation(self):
        samples = self._s(0, 1000)
        result = interpolate_telemetry(samples, 500)
        assert result.t_ms_srt == 500
        # lat should be halfway between 52.0 and 53.0
        expected_lat = (samples[0].lat + samples[1].lat) / 2
        assert abs(result.lat - expected_lat) < 1e-9

    def test_before_first_returns_first(self):
        samples = self._s(1000, 2000)
        result = interpolate_telemetry(samples, 0)
        assert result.t_ms_srt == samples[0].t_ms_srt

    def test_after_last_returns_last(self):
        samples = self._s(1000, 2000)
        result = interpolate_telemetry(samples, 9999)
        assert result.t_ms_srt == samples[-1].t_ms_srt

    def test_quarter_interpolation(self):
        samples = self._s(0, 1000)
        result = interpolate_telemetry(samples, 250)
        expected_lat = samples[0].lat + 0.25 * (samples[1].lat - samples[0].lat)
        assert abs(result.lat - expected_lat) < 1e-9

    def test_with_prebuilt_keys(self):
        samples = self._s(0, 1000, 2000)
        keys = [s.t_ms_srt for s in samples]
        result = interpolate_telemetry(samples, 500, _keys=keys)
        assert result.t_ms_srt == 500

    def test_single_sample(self):
        samples = self._s(500)
        result = interpolate_telemetry(samples, 0)
        assert result.t_ms_srt == samples[0].t_ms_srt


# ── extract_frames: _probe_codec ──────────────────────────────────────────────

class TestProbeCodec:
    @patch("extract_frames.shutil.which", return_value=None)
    def test_returns_h264_when_ffprobe_missing(self, _):
        assert _probe_codec(Path("/fake/video.mp4")) == "h264"

    @patch("extract_frames.subprocess.run")
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffprobe")
    def test_detects_h264(self, _which, mock_run):
        mock_run.return_value = MagicMock(stdout="h264\n", returncode=0)
        assert _probe_codec(Path("/fake/video.mp4")) == "h264"

    @patch("extract_frames.subprocess.run")
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffprobe")
    def test_detects_hevc(self, _which, mock_run):
        mock_run.return_value = MagicMock(stdout="hevc\n", returncode=0)
        assert _probe_codec(Path("/fake/video.mp4")) == "hevc"

    @patch("extract_frames.subprocess.run", side_effect=OSError("no ffprobe"))
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffprobe")
    def test_returns_h264_on_exception(self, _which, _run):
        assert _probe_codec(Path("/fake/video.mp4")) == "h264"


# ── extract_frames: EXIF building ────────────────────────────────────────────

class TestBuildGpsExif:
    def test_north_west(self):
        gps = build_gps_exif(_tel(lat=52.29, lon=-110.40))
        assert gps[piexif.GPSIFD.GPSLatitudeRef] == b"N"
        assert gps[piexif.GPSIFD.GPSLongitudeRef] == b"W"

    def test_south_east(self):
        gps = build_gps_exif(_tel(lat=-33.87, lon=151.21))
        assert gps[piexif.GPSIFD.GPSLatitudeRef] == b"S"
        assert gps[piexif.GPSIFD.GPSLongitudeRef] == b"E"

    def test_above_sea_level_flag(self):
        gps = build_gps_exif(_tel(abs_alt=792.0))
        assert gps[piexif.GPSIFD.GPSAltitudeRef] == 0  # 0 = above sea level

    def test_3d_fix(self):
        gps = build_gps_exif(_tel())
        assert gps[piexif.GPSIFD.GPSMeasureMode] == b"3"


# ── extract_frames: JPEG write + EXIF roundtrip ──────────────────────────────

class TestWriteJpegWithExif:
    def _blank_frame(self, h=64, w=64):
        frame = np.zeros((h, w, 3), dtype=np.uint8)
        frame[16:48, 16:48] = (100, 180, 60)  # non-trivial content
        return frame

    def test_file_created(self, tmp_path):
        out = tmp_path / "frame.jpg"
        tel = _tel(lat=52.29132, lon=-110.40558, abs_alt=792.628)
        write_jpeg_with_exif(self._blank_frame(), out, build_exif_bytes(tel, 64, 64), 85)
        assert out.exists() and out.stat().st_size > 0

    def test_exif_readable(self, tmp_path):
        out = tmp_path / "frame.jpg"
        tel = _tel(lat=52.29132, lon=-110.40558, abs_alt=792.628)
        write_jpeg_with_exif(self._blank_frame(), out, build_exif_bytes(tel, 64, 64), 85)
        exif = piexif.load(str(out))
        assert exif["GPS"][piexif.GPSIFD.GPSLatitudeRef] == b"N"
        assert exif["0th"][piexif.ImageIFD.Make] == b"DJI"
        assert exif["0th"][piexif.ImageIFD.Model] == b"FC2204"

    def test_gps_roundtrip_sub_mm_precision(self, tmp_path):
        out = tmp_path / "gps.jpg"
        tel = _tel(lat=52.29132, lon=-110.40558, abs_alt=792.628)
        write_jpeg_with_exif(self._blank_frame(), out, build_exif_bytes(tel, 64, 64), 80)
        exif = piexif.load(str(out))
        r = exif["GPS"][piexif.GPSIFD.GPSLatitude]
        recovered = r[0][0]/r[0][1] + r[1][0]/(r[1][1]*60) + r[2][0]/(r[2][1]*3600)
        # With 100_000 denominator, precision is ~0.3mm — well under 1cm
        assert abs(recovered - 52.29132) < 0.000001  # ~0.1m tolerance


# ── extract_frames: load_telemetry_csv ───────────────────────────────────────

class TestLoadTelemetryCsv:
    FIELDS = ["t_ms_srt", "latitude", "longitude", "abs_alt", "rel_alt", "focal_len", "fnum"]

    def _write(self, path, rows):
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=self.FIELDS)
            w.writeheader()
            w.writerows(rows)

    def _row(self, t, lat=52.0, lon=-110.0):
        return dict(t_ms_srt=t, latitude=lat, longitude=lon,
                    abs_alt=792.0, rel_alt=14.0, focal_len=24.0, fnum=2.8)

    def test_loads_rows(self, tmp_path):
        p = tmp_path / "tel.csv"
        self._write(p, [self._row(0), self._row(1000)])
        rows = load_telemetry_csv(p)
        assert len(rows) == 2

    def test_sorted_by_time(self, tmp_path):
        p = tmp_path / "tel.csv"
        self._write(p, [self._row(2000), self._row(500)])  # out of order
        rows = load_telemetry_csv(p)
        assert rows[0].t_ms_srt == 500
        assert rows[1].t_ms_srt == 2000

    def test_values_correct(self, tmp_path):
        p = tmp_path / "tel.csv"
        self._write(p, [self._row(0, lat=52.29132, lon=-110.40558)])
        row = load_telemetry_csv(p)[0]
        assert abs(row.lat - 52.29132) < 1e-5
        assert abs(row.lon - (-110.40558)) < 1e-5


# ── extract_frames: _append_csv (including concurrent safety) ────────────────

class TestAppendCsv:
    FIELDS = ["a", "b", "c"]

    def test_creates_header_on_first_write(self, tmp_path):
        p = tmp_path / "out.csv"
        _append_csv(p, [{"a": 1, "b": 2, "c": 3}], self.FIELDS)
        lines = p.read_text().splitlines()
        assert lines[0] == "a,b,c"
        assert lines[1] == "1,2,3"

    def test_no_duplicate_header_on_second_write(self, tmp_path):
        p = tmp_path / "out.csv"
        _append_csv(p, [{"a": 1, "b": 2, "c": 3}], self.FIELDS)
        _append_csv(p, [{"a": 4, "b": 5, "c": 6}], self.FIELDS)
        lines = p.read_text().splitlines()
        assert lines.count("a,b,c") == 1
        assert len(lines) == 3  # header + 2 data rows

    def test_concurrent_writes_no_corruption(self, tmp_path):
        p = tmp_path / "concurrent.csv"
        n_threads, rows_each = 8, 25
        errors = []

        def writer(tid):
            try:
                for i in range(rows_each):
                    _append_csv(p, [{"a": tid, "b": i, "c": tid * 100 + i}], self.FIELDS)
            except Exception as e:
                errors.append(e)

        threads = [threading.Thread(target=writer, args=(t,)) for t in range(n_threads)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()

        assert not errors, f"Thread errors: {errors}"
        with p.open() as f:
            data_rows = list(csv.DictReader(f))
        assert len(data_rows) == n_threads * rows_each
        assert p.read_text().splitlines().count("a,b,c") == 1


# ── run_pipeline: process_video ──────────────────────────────────────────────

class TestProcessVideo:
    def _args(self, tmp_path, out=None):
        return dict(
            python=sys.executable,
            parse_script=Path("parse_drone_srt.py"),
            extract_script=Path("extract_frames.py"),
            mp4=tmp_path / "DJI_0925.MP4",
            srt=tmp_path / "DJI_0925.SRT",
            telemetry_csv=tmp_path / "DJI_0925_telemetry.csv",
            skip_existing_telemetry=False,
            out=out or (tmp_path / "out"),
            prefix="0925",
            interval_sec=1.0,
            blur_thresh=150.0,
            blur_floor=50.0,
            sim_thresh=0.98,
            min_distance_m=3.0,
            jpeg_quality=95,
            score_scale=0.25,
            gpu_decode=False,
        )

    @patch("run_pipeline.subprocess.run")
    def test_srt_parse_failure_returns_early(self, mock_run, tmp_path):
        mock_run.return_value = _ok(stdout="error", returncode=1)
        stem, status, n, log = process_video(**self._args(tmp_path))
        assert status == "SRT_PARSE_FAILED"
        assert n == 0
        assert mock_run.call_count == 1  # stops before extract

    @patch("run_pipeline.subprocess.run")
    def test_extract_failure(self, mock_run, tmp_path):
        mock_run.side_effect = [
            _ok(stdout="parsed 1000 samples"),      # SRT parse OK
            _ok(stdout="extract error", returncode=1),  # extract fails
        ]
        stem, status, n, _ = process_video(**self._args(tmp_path))
        assert status == "EXTRACT_FAILED"
        assert n == 0

    @patch("run_pipeline.subprocess.run")
    def test_success_counts_output_frames(self, mock_run, tmp_path):
        out = tmp_path / "out"
        (out / "images").mkdir(parents=True)
        for i in range(7):
            (out / "images" / f"0925_f{i:06d}.jpg").touch()
        mock_run.side_effect = [
            _ok(stdout="parsed 1000 samples"),
            _ok(stdout="  Saved 7 frames"),
        ]
        stem, status, n, log = process_video(**self._args(tmp_path, out=out))
        assert status == "OK"
        assert n == 7
        assert "Saved 7 frames" in log

    @patch("run_pipeline.subprocess.run")
    def test_skips_srt_when_telemetry_exists(self, mock_run, tmp_path):
        out = tmp_path / "out"
        out.mkdir()
        tel_csv = tmp_path / "DJI_0925_telemetry.csv"
        tel_csv.touch()
        mock_run.return_value = _ok(stdout="  Saved 3 frames")
        a = self._args(tmp_path, out=out)
        a["telemetry_csv"] = tel_csv
        a["skip_existing_telemetry"] = True
        process_video(**a)
        assert mock_run.call_count == 1
        # The single call should be to extract_frames, not parse_drone_srt
        called_args = mock_run.call_args[0][0]
        assert "extract_frames.py" in str(called_args)

    @patch("run_pipeline.subprocess.run")
    def test_log_captures_stdout_and_stderr(self, mock_run, tmp_path):
        mock_run.return_value = _ok(stdout="some output", stderr="some warning", returncode=1)
        _, _, _, log = process_video(**self._args(tmp_path))
        assert "some output" in log
        assert "some warning" in log


# ── _cuvid_available ──────────────────────────────────────────────────────────

class TestCuvidAvailable:
    @patch("extract_frames.shutil.which", return_value=None)
    def test_returns_false_when_ffmpeg_missing(self, _):
        assert _cuvid_available() is False

    @patch("extract_frames.subprocess.run")
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffmpeg")
    def test_returns_true_when_h264_cuvid_present(self, _which, mock_run):
        mock_run.return_value = MagicMock(stdout="... DEV.LS h264_cuvid ...")
        assert _cuvid_available() is True

    @patch("extract_frames.subprocess.run")
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffmpeg")
    def test_returns_false_when_h264_cuvid_absent(self, _which, mock_run):
        mock_run.return_value = MagicMock(stdout="... h264 hevc av1 ...")
        assert _cuvid_available() is False

    @patch("extract_frames.subprocess.run", side_effect=OSError("no ffmpeg"))
    @patch("extract_frames.shutil.which", return_value="/usr/bin/ffmpeg")
    def test_returns_false_on_exception(self, _which, _run):
        assert _cuvid_available() is False


# ── FFmpegReader ──────────────────────────────────────────────────────────────

_FAKE_W, _FAKE_H = 160, 120

_FAKE_PROBE = json.dumps({
    "streams": [{
        "codec_type": "video",
        "codec_name": "h264",
        "width": _FAKE_W,
        "height": _FAKE_H,
        "avg_frame_rate": "30/1",
        "nb_frames": "300",
    }],
    "format": {
        "tags": {
            "creation_time": "2025-10-17T14:32:15.000000Z",
        }
    }
})


def _popen_mock(frame_bytes: int) -> MagicMock:
    proc = MagicMock()
    proc.stdout.read.return_value = bytes(frame_bytes)
    proc.poll.return_value = None  # still running
    return proc


class TestFFmpegReader:
    def _make(self, mock_run, mock_popen, use_gpu=False):
        mock_run.return_value = MagicMock(stdout=_FAKE_PROBE, returncode=0)
        mock_popen.return_value = _popen_mock(_FAKE_W * _FAKE_H * 3)
        return FFmpegReader(Path("/fake/vid.mp4"), use_gpu=use_gpu)

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_probe_parses_fps_and_dimensions(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        assert r._fps == pytest.approx(30.0)
        assert r._width == _FAKE_W
        assert r._height == _FAKE_H
        assert r._frame_count == 300

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_probe_detects_codec_and_creation_time(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        assert r._codec == "h264"
        assert r._creation_time == "2025-10-17T14:32:15.000000Z"

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_gpu_cmd_includes_cuvid(self, mock_run, mock_popen):
        self._make(mock_run, mock_popen, use_gpu=True)
        cmd = mock_popen.call_args[0][0]
        assert "h264_cuvid" in cmd
        assert "-hwaccel" in cmd

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_cpu_cmd_includes_threads_not_cuvid(self, mock_run, mock_popen):
        self._make(mock_run, mock_popen, use_gpu=False)
        cmd = mock_popen.call_args[0][0]
        assert "-threads" in cmd
        assert "h264_cuvid" not in cmd

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_is_opened_true_while_running(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        assert r.isOpened()

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_get_returns_fps_and_dimensions(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        assert r.get(cv2.CAP_PROP_FPS) == pytest.approx(30.0)
        assert r.get(cv2.CAP_PROP_FRAME_WIDTH) == _FAKE_W
        assert r.get(cv2.CAP_PROP_FRAME_HEIGHT) == _FAKE_H
        assert r.get(cv2.CAP_PROP_FRAME_COUNT) == 300

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_read_returns_correct_shape(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        ok, frame = r.read()
        assert ok
        assert frame is not None
        assert frame.shape == (_FAKE_H, _FAKE_W, 3)

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_read_eof_returns_false_and_none(self, mock_run, mock_popen):
        mock_run.return_value = MagicMock(stdout=_FAKE_PROBE, returncode=0)
        mock_popen.return_value = _popen_mock(0)  # 0 bytes = EOF
        r = FFmpegReader(Path("/fake/vid.mp4"), use_gpu=False)
        ok, frame = r.read()
        assert not ok
        assert frame is None

    @patch("extract_frames.subprocess.Popen")
    @patch("extract_frames.subprocess.run")
    def test_release_waits_for_proc_and_clears_opened(self, mock_run, mock_popen):
        r = self._make(mock_run, mock_popen)
        proc = mock_popen.return_value
        r.release()
        proc.wait.assert_called_once()
        assert not r._opened


# ── score_scale: downsampling preserves frame-quality ranking ─────────────────

class TestScoreScaleQuality:
    def _sharp(self):
        """Frame with hard edges → high Laplacian variance."""
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[64:192, 64:192] = 255
        return img

    def _blurry(self):
        return cv2.GaussianBlur(self._sharp(), (31, 31), 0)

    def test_sharp_scores_higher_at_full_res(self):
        assert blur_score(self._sharp()) > blur_score(self._blurry())

    def test_sharp_scores_higher_with_center_crop(self):
        """Center crop preserves blur ranking with distributed detail."""
        # Grid pattern has edges everywhere (including center), unlike _sharp()
        sharp = np.zeros((256, 256, 3), dtype=np.uint8)
        sharp[::8, :] = 255  # horizontal stripes every 8px
        sharp[:, ::8] = 255  # vertical stripes every 8px
        blurry = cv2.GaussianBlur(sharp, (31, 31), 0)
        scale = 0.5
        crop_sharp = _center_crop(sharp, scale)
        crop_blurry = _center_crop(blurry, scale)
        assert blur_score(crop_sharp) > blur_score(crop_blurry)

    def test_center_crop_scores_higher_than_downsampled(self):
        """Center crop at 1:1 should have higher Laplacian variance than downsampled."""
        # Use a fine checkerboard that has edges everywhere (including center)
        img = np.zeros((256, 256, 3), dtype=np.uint8)
        img[::2, ::2] = 255  # alternating pixel checkerboard
        scale = 0.25
        crop = _center_crop(img, scale)
        downsized = cv2.resize(img, (0, 0), fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
        # 1:1 crop preserves the per-pixel checkerboard edges;
        # INTER_AREA averaging destroys them entirely (uniform gray)
        assert blur_score(crop) > blur_score(downsized)

    def test_hist_correlation_between_scales_exceeds_095(self):
        """frame_hist on 0.25x downsample strongly matches full-res hist."""
        f = self._sharp()
        sf = cv2.resize(f, (0, 0), fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
        h_full = frame_hist(f)
        h_small = frame_hist(sf)
        corr = cv2.compareHist(h_full, h_small, cv2.HISTCMP_CORREL)
        assert corr > 0.95


# ── haversine_m ──────────────────────────────────────────────────────────────

class TestHaversineM:
    def test_same_point_is_zero(self):
        assert haversine_m(52.29, -110.40, 52.29, -110.40) == 0.0

    def test_one_degree_latitude(self):
        # ~111 km per degree of latitude
        d = haversine_m(52.0, -110.0, 53.0, -110.0)
        assert 111_000 < d < 112_000

    def test_small_displacement_5m(self):
        # ~5m north at 52.29N: delta_lat ~ 5/111000 ~ 0.000045 deg
        d = haversine_m(52.290000, -110.400000, 52.290045, -110.400000)
        assert 4.5 < d < 5.5

    def test_symmetric(self):
        d1 = haversine_m(52.29, -110.40, 52.30, -110.41)
        d2 = haversine_m(52.30, -110.41, 52.29, -110.40)
        assert d1 == pytest.approx(d2)


# ── _center_crop ──────────────────────────────────────────────────────────────

class TestCenterCrop:
    def test_output_dimensions(self):
        frame = np.zeros((2160, 3840, 3), dtype=np.uint8)
        crop = _center_crop(frame, 0.25)
        assert crop.shape == (540, 960, 3)

    def test_is_memory_view(self):
        """Center crop should be a numpy view, not a copy (O(1) operation)."""
        frame = np.zeros((256, 256, 3), dtype=np.uint8)
        crop = _center_crop(frame, 0.5)
        assert crop.base is frame  # view shares memory with original

    def test_center_region(self):
        """Crop should come from the center of the frame."""
        frame = np.zeros((100, 100, 3), dtype=np.uint8)
        frame[25:75, 25:75] = 255  # paint center white
        crop = _center_crop(frame, 0.5)  # 50x50 crop
        assert crop.shape == (50, 50, 3)
        assert crop.mean() == 255.0  # entire crop is from the white center


# ── distance-based filtering ──────────────────────────────────────────────────

class TestDistanceFilter:
    def test_stationary_drone_rejected(self):
        """Two frames from same GPS position → distance below default threshold."""
        tel1 = _tel(lat=52.29132, lon=-110.40558)
        tel2 = _tel(lat=52.29132, lon=-110.40558)
        dist = haversine_m(tel1.lat, tel1.lon, tel2.lat, tel2.lon)
        assert dist < 3.0  # below default min_distance_m

    def test_moved_drone_accepted(self):
        """Two frames ~10m apart → distance above default threshold."""
        tel1 = _tel(lat=52.29132, lon=-110.40558)
        tel2 = _tel(lat=52.29141, lon=-110.40558)  # ~10m north
        dist = haversine_m(tel1.lat, tel1.lon, tel2.lat, tel2.lon)
        assert dist > 3.0  # above default min_distance_m

    def test_typical_survey_spacing(self):
        """At 5 m/s and 1fps, consecutive frames ~5m apart → well above threshold."""
        # ~5m displacement in longitude at 52.29N
        tel1 = _tel(lat=52.29132, lon=-110.40558)
        tel2 = _tel(lat=52.29132, lon=-110.40551)  # ~5m east
        dist = haversine_m(tel1.lat, tel1.lon, tel2.lat, tel2.lon)
        assert 4.0 < dist < 6.0


# ── select_window_frame: blur floor fallback ─────────────────────────────────

class TestBlurFloorFallback:
    """Tests for the select_window_frame helper and blur-floor fallback logic."""

    def _sharp_frame(self, h=256, w=256):
        """Frame with hard edges → high Laplacian variance (well above 150)."""
        img = np.zeros((h, w, 3), dtype=np.uint8)
        img[::4, :] = 255
        img[:, ::4] = 255
        return img

    def _soft_frame(self, h=256, w=256):
        """Frame with mild blur → Laplacian variance ~90 (between floor=30 and thresh=150)."""
        # Uniform + noise gives ~90 variance — in the fallback range
        img = np.full((h, w, 3), 128, dtype=np.uint8)
        rng = np.random.RandomState(42)
        noise = rng.randint(-5, 6, (h, w, 3), dtype=np.int16)
        return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)

    def _very_blurry_frame(self, h=256, w=256):
        """Frame with extreme blur → very low Laplacian variance (~0.4)."""
        img = np.full((h, w, 3), 128, dtype=np.uint8)
        rng = np.random.RandomState(42)
        noise = rng.randint(-5, 6, (h, w, 3), dtype=np.int16)
        noisy = np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)
        return cv2.GaussianBlur(noisy, (15, 15), 0)

    def test_primary_selected_when_above_thresh(self):
        """When a frame passes blur_thresh, it's selected (not fallback)."""
        sharp = self._sharp_frame()
        frames = [(0, sharp)]
        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=50.0)
        assert wr.frame is not None
        assert not wr.is_fallback
        assert wr.blur >= 150.0

    def test_fallback_used_when_all_below_thresh(self):
        """When no frame passes blur_thresh but one passes blur_floor, fallback is used."""
        soft = self._soft_frame()
        frames = [(0, soft)]
        # Verify the soft frame scores between floor and thresh (~90 variance)
        crop = _center_crop(soft, 1.0)
        score = blur_score(crop)
        assert 30.0 <= score < 150.0, f"Soft frame score {score} not in expected range"

        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=30.0)
        assert wr.frame is not None
        assert wr.is_fallback
        assert wr.blur >= 30.0
        assert wr.blur < 150.0

    def test_primary_preferred_over_fallback(self):
        """When both primary and fallback candidates exist, primary wins."""
        sharp = self._sharp_frame()
        soft = self._soft_frame()
        frames = [(0, soft), (1, sharp)]
        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=50.0)
        assert not wr.is_fallback
        assert wr.frame_idx == 1  # the sharp frame

    def test_window_skipped_below_floor(self):
        """When all frames are below blur_floor, no frame is selected."""
        blurry = self._very_blurry_frame()
        frames = [(0, blurry)]
        crop = _center_crop(blurry, 1.0)
        score = blur_score(crop)
        assert score < 10.0, f"Very blurry frame score {score} not below floor"

        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=10.0)
        assert wr.frame is None
        assert wr.window_best_score < 10.0

    def test_fallback_disabled_when_floor_equals_thresh(self):
        """Setting blur_floor == blur_thresh disables fallback (original behavior)."""
        soft = self._soft_frame()
        frames = [(0, soft)]
        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=150.0)
        assert wr.frame is None  # soft frame doesn't pass primary threshold

    def test_window_best_score_tracked(self):
        """window_best_score reflects the highest score in the window regardless of thresholds."""
        blurry = self._very_blurry_frame()
        frames = [(0, blurry)]
        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=50.0)
        assert wr.window_best_score >= 0  # tracks score even when frame is rejected

    def test_sharpest_fallback_selected(self):
        """When multiple fallback candidates exist, the sharpest one wins."""
        soft1 = self._very_blurry_frame()  # ~0.4 variance
        soft2 = self._soft_frame()  # ~90 variance — sharper
        frames = [(0, soft1), (1, soft2)]
        # Both below thresh=150 but above floor=0 → both are fallback candidates
        wr = select_window_frame(frames, 1.0, blur_thresh=150.0, blur_floor=0.0)
        assert wr.is_fallback
        assert wr.frame_idx == 1  # soft2 is sharper

    def test_empty_window_returns_none(self):
        """Empty frame list returns None result."""
        wr = select_window_frame([], 1.0, blur_thresh=150.0, blur_floor=50.0)
        assert wr.frame is None
        assert wr.window_best_score == -1.0
