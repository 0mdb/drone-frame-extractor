FROM python:3.11-slim

# Runtime system dependencies:
#   ffmpeg / ffprobe  -- video decode used by extract_frames.py
#   libgl1, libglib   -- shared libs needed by opencv-python
#   gdal/proj         -- backing libraries for rasterio / pyproj
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        libgl1 \
        libglib2.0-0 \
        gdal-bin \
        libgdal-dev \
        proj-bin \
        libproj-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Install Python deps first so layer caches when only source changes.
COPY pyproject.toml ./
COPY parse_drone_srt.py extract_frames.py run_pipeline.py \
     check_overlap.py reproject_crs.py ./
COPY README.md ./
RUN pip install --no-cache-dir .

# /data is the canonical mount point for input footage and output datasets.
VOLUME ["/data"]
WORKDIR /data

ENTRYPOINT ["run-pipeline"]
CMD ["--help"]
