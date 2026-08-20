@echo off
setlocal
cd /d "%~dp0"
chcp 65001 >NUL

where py >NUL 2>NUL
if %ERRORLEVEL% EQU 0 (
    py -3 run_pipeline.py
) else (
    python run_pipeline.py
)

if %ERRORLEVEL% NEQ 0 (
    echo.
    echo Pipeline finished with an error. See the message above.
)
echo.
pause
