#!/usr/bin/env python3
"""Diagnose Metashape project coordinate system and camera positions."""
import sys
import Metashape

project_path = sys.argv[1]
doc = Metashape.Document()
doc.open(project_path)
chunk = doc.chunks[0]

print(f"Chunk CRS: {chunk.crs}")
print(f"Chunk transform scale: {chunk.transform.scale}")
print(f"Chunk transform matrix:\n{chunk.transform.matrix}")
print()

# Camera reference CRS
if hasattr(chunk, 'camera_crs'):
    print(f"Camera CRS: {chunk.camera_crs}")

# Check first few aligned cameras
aligned = [c for c in chunk.cameras if c.transform is not None]
print(f"\nAligned cameras: {len(aligned)}/{len(chunk.cameras)}")
print("\nFirst 5 camera reference positions:")
for cam in aligned[:5]:
    ref = cam.reference.location
    if ref:
        print(f"  {cam.label}: lon={ref.x:.6f}, lat={ref.y:.6f}, alt={ref.z:.2f}")
    else:
        print(f"  {cam.label}: no reference position")

print("\nFirst 5 camera estimated positions (chunk CRS):")
for cam in aligned[:5]:
    # Transform from internal to chunk CRS
    if chunk.transform.matrix and cam.transform:
        pos_internal = cam.transform.mulp(Metashape.Vector([0, 0, 0]))
        pos_geographic = chunk.transform.matrix.mulp(pos_internal)
        # Convert from ECEF/internal to CRS
        pos_crs = chunk.crs.project(chunk.transform.matrix.mulp(pos_internal))
        print(f"  {cam.label}: x={pos_crs.x:.6f}, y={pos_crs.y:.6f}, z={pos_crs.z:.2f}")

# Check point cloud bounds via chunk transform
if chunk.point_cloud:
    print(f"\nDense cloud: {chunk.point_cloud.point_count:,} points")

# Check region
print(f"\nChunk region center: {chunk.region.center}")
print(f"Chunk region size: {chunk.region.size}")
