#!/usr/bin/env python3
"""
run_metashape.py

Automated Metashape Pro processing for drone photogrammetry datasets.
Runs the full pipeline: add photos → align → dense cloud → classify ground →
DEM → orthomosaic → export (LAS, GeoTIFF).

Usage (from Windows command prompt or PowerShell)::

    "C:\\Program Files (x86)\\Agisoft Metashape\\metashape.exe" -r ^
        run_metashape.py ^
        --photos path\\to\\images ^
        --out path\\to\\output

Or from within Metashape GUI: Tools > Run Script > select this file.
"""

import argparse
import glob
import os
import sys
import time

import Metashape

# ── Configuration defaults ────────────────────────────────────────────────────

EXPORT_EPSG = 32612  # WGS 84 / UTM Zone 12N (export only — change for other zones)
QUALITY_THRESHOLD = 0.5  # Disable images below this quality score
ALIGN_DOWNSCALE = 1  # 0=Highest, 1=High, 2=Medium, 4=Low
DEPTH_DOWNSCALE = 2  # 1=Ultra, 2=High, 4=Medium, 8=Low
DEPTH_FILTER = Metashape.AggressiveFiltering


def elapsed(start):
    m, s = divmod(time.time() - start, 60)
    return f"{int(m)}m{int(s)}s"


def run(photos_dir, out_dir, project_name="site_a"):
    t0 = time.time()

    os.makedirs(out_dir, exist_ok=True)
    project_path = os.path.join(out_dir, f"{project_name}.psx")

    # Discover images (deduplicate for case-insensitive filesystems like NTFS)
    patterns = ["*.jpg", "*.JPG", "*.jpeg", "*.JPEG"]
    photos_set = set()
    for pat in patterns:
        for p in glob.glob(os.path.join(photos_dir, pat)):
            photos_set.add(os.path.normcase(os.path.abspath(p)))
    photos = sorted(photos_set)
    if not photos:
        print(f"ERROR: No JPEG images found in {photos_dir}")
        sys.exit(1)
    print(f"Found {len(photos)} images in {photos_dir}")

    # ── Initialize document ───────────────────────────────────────────────────
    doc = Metashape.Document()
    doc.save(project_path)

    chunk = doc.addChunk()
    chunk.label = project_name

    # Add photos (EXIF GPS will be read automatically as WGS84)
    chunk.addPhotos(photos)
    print(f"Added {len(chunk.cameras)} cameras")

    # Let chunk CRS stay as WGS84 geographic (auto-detected from EXIF GPS).
    # UTM projection is applied only at export time.
    print(f"Chunk CRS: {chunk.crs}")

    doc.save()

    # ── Estimate & filter image quality ───────────────────────────────────────
    print("\nEstimating image quality...")
    t = time.time()
    chunk.analyzeImages()
    disabled = 0
    for camera in chunk.cameras:
        try:
            quality = camera.meta["Image/Quality"]
        except (KeyError, TypeError):
            quality = None
        if quality is not None and float(quality) < QUALITY_THRESHOLD:
            camera.enabled = False
            disabled += 1
    enabled = sum(1 for c in chunk.cameras if c.enabled)
    print(f"  Quality check: {disabled} disabled (below {QUALITY_THRESHOLD}), "
          f"{enabled} enabled  [{elapsed(t)}]")
    doc.save()

    # ── Align photos ──────────────────────────────────────────────────────────
    print("\nMatching photos...")
    t = time.time()
    chunk.matchPhotos(
        downscale=ALIGN_DOWNSCALE,
        generic_preselection=True,
        reference_preselection=True,
        keypoint_limit=60000,
        tiepoint_limit=0,
    )
    print(f"  Match complete  [{elapsed(t)}]")

    print("Aligning cameras...")
    t = time.time()
    chunk.alignCameras()
    aligned = sum(1 for c in chunk.cameras if c.transform is not None)
    print(f"  Aligned {aligned}/{enabled} cameras  [{elapsed(t)}]")
    doc.save()

    if aligned == 0:
        print("ERROR: No cameras aligned. Check image overlap and GPS data.")
        sys.exit(1)

    # ── Optimize cameras ──────────────────────────────────────────────────────
    print("\nOptimizing camera alignment...")
    t = time.time()
    chunk.optimizeCameras(
        fit_f=True, fit_cx=True, fit_cy=True,
        fit_b1=True, fit_b2=True,
        fit_k1=True, fit_k2=True, fit_k3=True,
        fit_p1=True, fit_p2=True,
        adaptive_fitting=True,
    )
    print(f"  Optimization complete  [{elapsed(t)}]")
    doc.save()

    # ── Build depth maps ──────────────────────────────────────────────────────
    print("\nBuilding depth maps...")
    t = time.time()
    chunk.buildDepthMaps(
        downscale=DEPTH_DOWNSCALE,
        filter_mode=DEPTH_FILTER,
    )
    print(f"  Depth maps complete  [{elapsed(t)}]")
    doc.save()

    # ── Build dense point cloud ───────────────────────────────────────────────
    print("\nBuilding dense point cloud...")
    t = time.time()
    chunk.buildPointCloud(
        point_colors=True,
        point_confidence=True,
    )
    n_points = chunk.point_cloud.point_count if chunk.point_cloud else 0
    print(f"  Dense cloud: {n_points:,} points  [{elapsed(t)}]")
    doc.save()

    # ── Classify ground points (optional) ────────────────────────────────────
    print("\nClassifying ground points...")
    t = time.time()
    try:
        chunk.point_cloud.classifyGroundPoints(
            max_angle=15.0,
            max_distance=1.0,
            max_terrain_slope=15.0,
            cell_size=50.0,
        )
        print(f"  Classification complete  [{elapsed(t)}]")
    except Exception as e:
        print(f"  Classification skipped: {e}")
        print("  (DEM will use all points instead of ground-only)")
    doc.save()

    # ── Build DEM ─────────────────────────────────────────────────────────────
    print("\nBuilding DEM...")
    t = time.time()
    chunk.buildDem(
        source_data=Metashape.PointCloudData,
        interpolation=Metashape.EnabledInterpolation,
    )
    print(f"  DEM complete  [{elapsed(t)}]")
    doc.save()

    # ── Build orthomosaic ─────────────────────────────────────────────────────
    print("\nBuilding orthomosaic...")
    t = time.time()
    chunk.buildOrthomosaic(
        surface_data=Metashape.ElevationData,
        blending_mode=Metashape.MosaicBlending,
    )
    print(f"  Orthomosaic complete  [{elapsed(t)}]")
    doc.save()

    # ── Export results ────────────────────────────────────────────────────────
    print("\nExporting results...")
    export_crs = Metashape.CoordinateSystem(f"EPSG::{EXPORT_EPSG}")
    print(f"  Export CRS: EPSG:{EXPORT_EPSG} (WGS 84 / UTM Zone 12N)")

    # Point cloud as LAS (projected to UTM)
    las_path = os.path.join(out_dir, f"{project_name}_cloud.las")
    chunk.exportPointCloud(
        path=las_path,
        source_data=Metashape.PointCloudData,
        save_point_color=True,
        save_point_classification=True,
        save_point_confidence=True,
        crs=export_crs,
    )
    print(f"  Point cloud: {las_path}")

    # Compression settings for GeoTIFFs
    compression = Metashape.ImageCompression()
    compression.tiff_tiled = True
    compression.tiff_overviews = True
    compression.tiff_compression = Metashape.ImageCompression.TiffCompressionLZW

    # DEM as GeoTIFF
    dem_path = os.path.join(out_dir, f"{project_name}_dem.tif")
    chunk.exportRaster(
        path=dem_path,
        source_data=Metashape.ElevationData,
        image_compression=compression,
    )
    print(f"  DEM: {dem_path}")

    # Orthomosaic as GeoTIFF
    ortho_path = os.path.join(out_dir, f"{project_name}_ortho.tif")
    chunk.exportRaster(
        path=ortho_path,
        source_data=Metashape.OrthomosaicData,
        image_compression=compression,
    )
    print(f"  Orthomosaic: {ortho_path}")

    doc.save()

    # ── Summary ───────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("METASHAPE PROCESSING COMPLETE")
    print(f"{'='*60}")
    print(f"  Project:      {project_path}")
    print(f"  Images:       {len(photos)} input, {enabled} enabled, {aligned} aligned")
    print(f"  Dense cloud:  {n_points:,} points")
    print(f"  Point cloud:  {las_path}")
    print(f"  DEM:          {dem_path}")
    print(f"  Orthomosaic:  {ortho_path}")
    print(f"  CRS:          EPSG:{EXPORT_EPSG} (WGS 84 / UTM Zone 12N)")
    print(f"  Total time:   {elapsed(t0)}")


if __name__ == "__main__":
    # When run via metashape-server.exe -r, sys.argv contains the script args
    # Strip the script filename from argv if present
    ap = argparse.ArgumentParser(
        description="Automated Metashape photogrammetry processing."
    )
    ap.add_argument(
        "--photos", type=str, required=True,
        help="Directory containing geotagged JPEG images"
    )
    ap.add_argument(
        "--out", type=str, required=True,
        help="Output directory for project, LAS, and GeoTIFFs"
    )
    ap.add_argument(
        "--name", type=str, default="site_a",
        help="Project name prefix for output files (default: site_a)"
    )
    args = ap.parse_args()
    run(args.photos, args.out, args.name)
