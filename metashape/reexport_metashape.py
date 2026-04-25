#!/usr/bin/env python3
"""
Re-export Metashape outputs with proper CRS (EPSG:32612 UTM 12N).
"""
import os
import sys
import time

import Metashape

EPSG_CODE = 32612


def elapsed(start):
    m, s = divmod(time.time() - start, 60)
    return f"{int(m)}m{int(s)}s"


def run(project_path):
    t0 = time.time()
    out_dir = os.path.dirname(project_path)
    project_name = os.path.splitext(os.path.basename(project_path))[0]

    print(f"Loading project: {project_path}")
    doc = Metashape.Document()
    doc.open(project_path)
    chunk = doc.chunks[0]

    crs = Metashape.CoordinateSystem(f"EPSG::{EPSG_CODE}")
    print(f"Target CRS: EPSG:{EPSG_CODE}")
    print(f"Chunk CRS: {chunk.crs}")
    print(f"Cameras: {len(chunk.cameras)}, "
          f"aligned: {sum(1 for c in chunk.cameras if c.transform)}")
    if chunk.point_cloud:
        print(f"Dense cloud: {chunk.point_cloud.point_count:,} points")

    # ── Export point cloud as LAS with CRS ───────────────────────────────────
    print("\nExporting point cloud (georeferenced)...")
    t = time.time()
    las_path = os.path.join(out_dir, f"{project_name}_cloud.las")
    chunk.exportPointCloud(
        path=las_path,
        source_data=Metashape.PointCloudData,
        save_point_color=True,
        save_point_classification=True,
        save_point_confidence=True,
        crs=crs,
    )
    print(f"  Point cloud: {las_path}  [{elapsed(t)}]")

    # ── Export DEM as GeoTIFF with CRS ───────────────────────────────────────
    compression = Metashape.ImageCompression()
    compression.tiff_tiled = True
    compression.tiff_overviews = True
    compression.tiff_compression = Metashape.ImageCompression.TiffCompressionLZW

    print("Exporting DEM (georeferenced)...")
    t = time.time()
    dem_path = os.path.join(out_dir, f"{project_name}_dem.tif")
    chunk.exportRaster(
        path=dem_path,
        source_data=Metashape.ElevationData,
        image_compression=compression,
        projection=crs,
    )
    print(f"  DEM: {dem_path}  [{elapsed(t)}]")

    print("Exporting orthomosaic (georeferenced)...")
    t = time.time()
    ortho_path = os.path.join(out_dir, f"{project_name}_ortho.tif")
    chunk.exportRaster(
        path=ortho_path,
        source_data=Metashape.OrthomosaicData,
        image_compression=compression,
        projection=crs,
    )
    print(f"  Orthomosaic: {ortho_path}  [{elapsed(t)}]")

    print(f"\nDone in {elapsed(t0)}")


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--project", required=True)
    args = ap.parse_args()
    run(args.project)
