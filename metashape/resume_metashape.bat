@echo off
REM Resume Metashape from existing dense cloud: builds DEM, ortho, exports
REM Pass .psx project path as first argument, or edit PROJECT_PATH below.
set SCRIPT_DIR=%~dp0
set PROJECT_PATH=%~1
if "%PROJECT_PATH%"=="" set PROJECT_PATH=%SCRIPT_DIR%site_a_metashape\site_a.psx

echo Starting Metashape resume at %date% %time%
"C:\Program Files (x86)\Agisoft Metashape\metashape.exe" --opengl software -r ^
    "%SCRIPT_DIR%resume_metashape.py" ^
    --project "%PROJECT_PATH%" 2>&1
echo.
echo Metashape exited with code %ERRORLEVEL% at %date% %time%
