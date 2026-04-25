# Drone Capture Guide — DJI Mavic 3

Field-tested procedures and lessons learned for capturing drone video that produces clean photogrammetry outputs through this pipeline.

## Hardware

| Item | Spec |
|------|------|
| Aircraft | DJI Mavic 3 (Standard) |
| Sensor | 4/3" CMOS (17.3 mm wide), rolling shutter |
| Camera model (EXIF) | FC2204 |
| Lens | 24 mm equiv (12 mm actual), f/2.8 fixed |
| Video | 4K 3840x2160, H.265/HEVC, 60 fps |
| Telemetry | DJI SRT sidecar — GPS, altitude, ISO, shutter, focal length per frame |
| FOV | 84° horizontal |

## Pre-Flight Checklist

1. **Record in 4K / 60 fps / H.265.** The pipeline expects 4K resolution. 60 fps gives the blur filter more candidates per time window. H.265 is decoded via NVDEC (GPU) or ffmpeg CPU fallback.
2. **Ensure SRT recording is enabled** in DJI Fly app settings (Camera → Advanced → Subtitle). Without the `.SRT` file, there is no GPS telemetry and the pipeline cannot geotag frames.
3. **Set white balance to a fixed value** (e.g., Sunny / 5500K). Auto white balance causes colour shifts between frames that degrade histogram-based duplicate filtering and photogrammetry colour consistency.
4. **Set exposure to manual or shutter-priority.** Auto exposure changes ISO/shutter mid-flight, which introduces inconsistent noise and motion blur. A fast shutter (1/1000 or faster) is critical for sharp frames.
5. **Format the SD card** before the survey flight to avoid fragmented writes or filename collisions.
6. **Calibrate the compass** if flying at a new site or if the DJI app prompts.
7. **Check GPS lock** — wait for 10+ satellites before takeoff. The SRT telemetry precision is only as good as the GPS fix.

## Flight Planning

### Altitude

- **10–20 m AGL** is the tested range. A typical survey can be flown at **~14.5 m AGL**.
- Lower = better GSD (ground sample distance) but narrower footprint and harder to maintain overlap.
- At 14.5 m AGL with the Mavic 3:
  - GSD ≈ **0.36 cm/pixel** (excellent for site-scale photogrammetry)
  - Ground footprint ≈ **27 m × 15 m** per frame

### Speed

- **Slow and steady.** 2–4 m/s ground speed keeps motion blur low and overlap high.
- At 3 m/s with `--interval-sec 0.5` (2 fps extraction), frames are ~1.5 m apart → **~94% frontal overlap**. That is ideal.
- At 5 m/s the same settings give ~2.5 m spacing → **~90% overlap**. Still good.
- Above 6–7 m/s, you start losing overlap and blur filtering rejects more frames. Not recommended for photogrammetry passes.

### Flight Pattern

- **Parallel passes (lawnmower pattern)** with 60–70% sidelap between adjacent tracks. Plan track spacing based on altitude:

  | AGL | Footprint width | 70% sidelap spacing |
  |-----|----------------|---------------------|
  | 10 m | ~10 m | ~3 m |
  | 15 m | ~15 m | ~4.5 m |
  | 20 m | ~20 m | ~6 m |

- **Crosshatch (two perpendicular passes)** significantly improves point cloud quality. If battery allows, fly a second pass rotated 90°.
- **Fly each pass as a single continuous video.** The pipeline works per-video, so start recording before you begin the pass and stop after you finish.
- **Overlap the start/end of passes** with adjacent videos by 5–10 seconds. The pipeline deduplicates by GPS distance, so this doesn't cost extra frames but ensures no gaps at video boundaries.

### What to Avoid

- **Hovering.** Stationary footage yields duplicate frames that are GPS-distance filtered. Keep moving.
- **Rapid yaw (panning).** Turning quickly causes motion blur that the Laplacian filter catches, but you lose usable frames. Gentle turns only.
- **Flying into the sun.** Lens flare and extreme dynamic range degrade both blur scores and photogrammetry matching.
- **Shooting in high wind.** Wind gusts cause altitude and position jitter. The GPS in the SRT is ±1–2 m accuracy — wind-induced movement on top of that increases positioning error.

## Camera Settings — What Worked

These settings produced clean results in field testing (October, mid-afternoon, overcast to partly cloudy):

| Setting | Value | Notes |
|---------|-------|-------|
| Resolution | 4K (3840×2160) | Required for pipeline |
| Frame rate | 60 fps | More candidates per blur-filter window |
| Codec | H.265 (HEVC) | Smaller files, hardware decode support |
| Shutter | 1/1250 | Fast enough to freeze motion at 3 m/s |
| ISO | 100 | Base ISO, lowest noise |
| Aperture | f/2.8 | Fixed on Mavic 3 |
| White balance | 5500K (Sunny) | Fixed — avoids colour shifts |
| Colour profile | Normal / D-Cinelike | Normal is fine; D-Cinelike gives more post flexibility but needs colour correction |
| Subtitles (SRT) | ON | Critical — this is the GPS telemetry source |

## Pipeline Settings — What Worked

### Dense photogrammetry (site mapping)

```bash
uv run python run_pipeline.py \
  --flyover /path/to/footage \
  --out site_dataset \
  --interval-sec 0.5 \
  --blur-thresh 150 \
  --blur-floor 50 \
  --min-distance-m 1.5 \
  --sim-thresh 0.98
```

- `--interval-sec 0.5` (2 fps) — Best balance of coverage and quality. Every 0.5s window, the sharpest frame is selected.
- `--min-distance-m 1.5` — Tight spacing for dense overlap. At 14.5 m AGL this gives ~94% frontal overlap.
- `--blur-floor 50` — Fallback: if no frame in a window passes 150, accept the sharpest one as long as it scores above 50. Prevents gaps in turns and shadows.
- Produced **~120–180 frames per 3-minute video**, 400–700 total for a 7-video survey.

### Sparse / quick preview

```bash
uv run python run_pipeline.py \
  --flyover /path/to/footage \
  --out preview_dataset \
  --interval-sec 2.0 \
  --min-distance-m 5.0
```

Lower frame count, faster processing. Good for a quick ODM preview before committing to a full dense run.

## Lessons Learned

### GPS distance filter is more reliable than histogram similarity
The `--min-distance-m` filter (Haversine GPS distance) is the primary duplicate suppressor. Histogram similarity (`--sim-thresh`) is a secondary check. Over flat, homogeneous terrain (gravel, snow, grass, sand), histograms look identical even when the camera has moved significantly. GPS distance doesn't have this problem.

### The blur fallback (`--blur-floor`) prevents gaps
Without the fallback, turns, shadows, and low-light sections can produce multi-second gaps with zero accepted frames. A gap in coverage means a hole in the point cloud. The fallback accepts a softer frame (score 50–150) rather than leaving a hole. The `check_overlap.py` QA report flags these as fallback frames so you know where quality is weaker.

### Rolling shutter must be corrected in photogrammetry, not extraction
The Mavic 3 standard camera uses a CMOS rolling shutter. Each frame has slight geometric distortion from the sensor scanning top-to-bottom while the drone moves. The extraction pipeline saves frames as-is — correction happens downstream:
- **Metashape:** Handles it automatically during alignment.
- **ODM:** Use the `--rolling-shutter` flag (included in the pipeline's auto-generated ODM command).

### EXIF GPS precision is not the bottleneck
The pipeline stores GPS coordinates with a 100,000 denominator in EXIF (sub-mm encoding precision). The actual accuracy bottleneck is the DJI GPS receiver: ±1–2 m horizontal. This is fine for photogrammetry — the bundle adjustment in Metashape/ODM optimises camera positions far beyond raw GPS accuracy.

### Altitude source matters for CRS reprojection
The SRT provides two altitudes:
- `rel_alt`: Height above takeoff point (useful for quick checks, not for survey)
- `abs_alt`: WGS84 ellipsoidal height (used by default, correct for photogrammetry)

For example, in central Alberta the ellipsoidal-to-orthometric correction is ~+19.7 m (CGG2013 geoid). Use `reproject-crs` after Metashape/ODM to convert to your target CRS — defaults are NAD83(CSRS) + CGVD2013 (EPSG:6655); override with `--target-horiz-epsg` and `--target-compound-epsg` for other regions.

### Two-area surveys should be split before photogrammetry
If you fly two physically separated areas in one session (e.g., different
buildings, fields, or sides of a road), split the extracted images into
separate photogrammetry projects. Metashape and ODM struggle to align images
from disjoint areas. Check `dataset_geotags.csv` for GPS clusters — a clear
gap between clusters means two projects.

### Video file naming matters
DJI names videos sequentially (`DJI_0925.MP4`, `DJI_0926.MP4`, ...) with matching SRT files. The pipeline discovers pairs by matching `DJI_*.MP4` to `DJI_*.SRT` in the same directory. If you rename files, keep the naming consistent. The pipeline uses the numeric portion as the output prefix (e.g., `0925_f000000.jpg`).

### Run overlap QA before photogrammetry
The pipeline runs `check_overlap.py` automatically after extraction. Read the report:
- **PASS (≥70% overlap):** Good to go.
- **MARGINAL (50–70%):** Will probably stitch but may have thin areas. Consider re-extracting with `--interval-sec 0.5` if you used 1.0.
- **FAIL (<50%):** Gaps likely. Either re-fly the area or accept holes in the output.

### GPU decode is worth it
On a system with an NVIDIA GPU, `--gpu-decode` (default: on) uses NVDEC hardware decoding for H.265. This is 3–5x faster than CPU decode for 4K/60fps video. If you see ffmpeg errors about `hevc_cuvid`, fall back with `--no-gpu-decode`.

## Photogrammetry Processing

### Metashape (recommended for survey-grade output)

Use `metashape/run_metashape.bat` on Windows:
```
metashape\run_metashape.bat C:\path\to\dataset
```

Key settings in `run_metashape.py`:
- Alignment quality: High (downscale=1)
- Depth maps: High (downscale=2) with aggressive filtering
- Ground classification: max_angle=15°, max_distance=1.0m
- Export: LAS (color + classification), GeoTIFF DEM, GeoTIFF orthomosaic
- Default CRS: WGS 84 / UTM Zone 12N (EPSG:32612) — update for other zones

### OpenDroneMap (open-source alternative)

The pipeline auto-generates the ODM docker command after extraction:
```bash
docker run -ti --rm \
  -v /path/to/dataset:/datasets/code \
  opendronemap/odm \
  --feature-quality ultra \
  --min-num-features 10000 \
  --mesh-size 300000 \
  --pc-quality high \
  --ignore-gsd \
  --rolling-shutter \
  --dtm --dsm
```

### CRS Reprojection

After Metashape/ODM produces outputs in WGS 84 / UTM:
```bash
reproject-crs --input-dir metashape_output/
```

The defaults convert WGS 84 / UTM 12N (EPSG:32612) to NAD83(CSRS) / UTM 12N
+ CGVD2013 (EPSG:6655) — the standard survey datum for central/northern
Alberta. The shift in that region is ~0.9 m E, ~0.8 m S horizontal, plus a
~+19.7 m vertical geoid correction (CGG2013 grid, auto-downloaded).

For other regions or projects, override the EPSG codes:
- `--source-las-epsg`, `--target-horiz-epsg`, `--target-compound-epsg`
- `--no-geoid` to skip the vertical step entirely (horizontal-only reprojection).

## Quick Reference — Recommended Settings by Scenario

| Scenario | AGL | Speed | `--interval-sec` | `--min-distance-m` | Expected overlap |
|----------|-----|-------|-------------------|--------------------|-----------------:|
| Dense site survey | 15 m | 3 m/s | 0.5 | 1.5 | >90% |
| Standard site survey | 15 m | 4 m/s | 1.0 | 3.0 | ~80% |
| Large area overview | 30 m | 5 m/s | 1.0 | 5.0 | ~70% |
| Quick preview | 20 m | 5 m/s | 2.0 | 5.0 | ~50% |
