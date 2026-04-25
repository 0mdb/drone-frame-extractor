@echo off
REM Full Metashape pipeline: photos -> align -> dense cloud -> DEM -> ortho -> export
REM Edit PHOTOS_DIR and OUT_DIR for your project, or pass them as arguments.
set SCRIPT_DIR=%~dp0
set PHOTOS_DIR=%~1
set OUT_DIR=%~2
if "%PHOTOS_DIR%"=="" set PHOTOS_DIR=%SCRIPT_DIR%site_a_dense\images
if "%OUT_DIR%"=="" set OUT_DIR=%SCRIPT_DIR%site_a_metashape

echo Starting Metashape processing at %date% %time%
"C:\Program Files (x86)\Agisoft Metashape\metashape.exe" --opengl software -r ^
    "%SCRIPT_DIR%run_metashape.py" ^
    --photos "%PHOTOS_DIR%" ^
    --out "%OUT_DIR%" 2>&1
echo.
echo Metashape exited with code %ERRORLEVEL% at %date% %time%
