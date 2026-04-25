#!/usr/bin/env python3
"""
resume_metashape.py

Resumes Metashape processing from a saved project that already has a dense
point cloud. Builds DEM, orthomosaic, and exports LAS + GeoTIFFs.

Usage::

    "C:\\Program Files (x86)\\Agisoft Metashape\\metashape.exe" -r ^
        resume_metashape.py ^
        --project path\\to\\project.psx
"""

import argparse
import os
import sys
import time

import Metashape

EPSG_CODE = 32612  # WGS 84 / UTM Zone 12N


def elapsed(start):
    m, s = divmod(time.time() - start, 60)
    return f"{int(m)}m{int(s)}s"


def run(project_path):
    t0 = time.time()
    out_dir = os.path.dirname(project_path)
    project_name = os.path.splitext(os.path.basename(project_path))[0]

    # ── Load existing project ────────────────────────────────────────────────
    print(f"Loading project: {project_path}")
    doc = Metashape.Document()
    doc.open(project_path)

    if not doc.chunks:
        print("ERROR: No chunks in project")
        sys.exit(1)

    chunk = doc.chunks[0]
    print(f"Chunk: {chunk.label}")
    print(f"Cameras: {len(chunk.cameras)} total, "
          f"{sum(1 for c in chunk.cameras if c.transform is not None)} aligned")

    if chunk.point_cloud:
        print(f"Dense cloud: {chunk.point_cloud.point_count:,} points")
    else:
        print("WARNING: No dense point cloud found in project")

    # ── Classify ground points (optional, may fail on some versions) ─────────
    if chunk.point_cloud:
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
            print(f"  Classification failed: {e}")
            print("  Continuing without ground classification...")
        doc.save()

    # ── Build DEM ────────────────────────────────────────────────────────────
    print("\nBuilding DEM...")
    t = time.time()
    chunk.buildDem(
        source_data=Metashape.PointCloudData,
        interpolation=Metashape.EnabledInterpolation,
    )
    print(f"  DEM complete  [{elapsed(t)}]")
    doc.save()

    # ── Build orthomosaic ────────────────────────────────────────────────────
    print("\nBuilding orthomosaic...")
    t = time.time()
    chunk.buildOrthomosaic(
        surface_data=Metashape.ElevationData,
        blending_mode=Metashape.MosaicBlending,
    )
    print(f"  Orthomosaic complete  [{elapsed(t)}]")
    doc.save()

    # ── Export results ───────────────────────────────────────────────────────
    print("\nExporting results...")

    # Point cloud as LAS
    las_path = os.path.join(out_dir, f"{project_name}_cloud.las")
    chunk.exportPointCloud(
        path=las_path,
        source_data=Metashape.PointCloudData,
        save_point_color=True,
        save_point_classification=True,
        save_point_confidence=True,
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

    # ── Summary ──────────────────────────────────────────────────────────────
    print(f"\n{'='*60}")
    print("METASHAPE RESUME COMPLETE")
    print(f"{'='*60}")
    print(f"  Project:      {project_path}")
    print(f"  Point cloud:  {las_path}")
    print(f"  DEM:          {dem_path}")
    print(f"  Orthomosaic:  {ortho_path}")
    print(f"  CRS:          EPSG:{EPSG_CODE} (WGS 84 / UTM Zone 12N)")
    print(f"  Total time:   {elapsed(t0)}")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(
        description="Resume Metashape processing from saved project."
    )
    ap.add_argument(
        "--project", type=str, required=True,
        help="Path to .psx project file with dense point cloud"
    )
    args = ap.parse_args()
    run(args.project)
