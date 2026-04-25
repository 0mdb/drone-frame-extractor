@echo off
REM Diagnostic: report CRS, camera positions, point cloud bounds
REM Pass .psx project path as first argument, or edit PROJECT_PATH below.
set SCRIPT_DIR=%~dp0
set PROJECT_PATH=%~1
if "%PROJECT_PATH%"=="" set PROJECT_PATH=%SCRIPT_DIR%site_a_metashape\site_a.psx

"C:\Program Files (x86)\Agisoft Metashape\metashape.exe" --opengl software -r ^
    "%SCRIPT_DIR%diag_metashape.py" "%PROJECT_PATH%" 2>&1
