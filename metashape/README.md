# Metashape automation (optional)

These scripts drive [Agisoft Metashape Pro](https://www.agisoft.com/) from
its embedded Python interpreter. They are **optional** — the rest of
`drone-frame-extractor` does not depend on Metashape — and **Windows-only**
because Metashape ships a native Windows executable.

| Script | Purpose |
|--------|---------|
| `run_metashape.py` | Full pipeline: align → dense cloud → DEM → orthomosaic → export LAS + GeoTIFF. |
| `resume_metashape.py` | Resume from an existing dense cloud (skip alignment). |
| `reexport_metashape.py` | Re-export point cloud + DEMs with updated CRS settings. |
| `diag_metashape.py` | Diagnostic: report CRS, camera positions, transform matrix, point cloud bounds. |

## Requirements

- Windows 10 / 11
- Agisoft Metashape Pro (commercial licence required)
- Standard Metashape install location: `C:\Program Files\Agisoft\Metashape Pro\metashape.exe`

## Running

The `.bat` wrappers launch each script under Metashape's Python interpreter.
From a Windows shell:

```cmd
metashape\run_metashape.bat
metashape\resume_metashape.bat
metashape\reexport_metashape.bat
metashape\diag_metashape.bat
```

If your Metashape executable is at a different path, edit the path at the
top of each `.bat` file.

## Excluded from the Docker image

These files are listed in `.dockerignore` — they would be dead weight inside
the Linux container since Metashape is not available there.
