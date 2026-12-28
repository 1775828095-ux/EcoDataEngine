@echo off
cd /d "%~dp0..\.."
".venv\Scripts\python.exe" "examples\run_engineering_case_air_quality.py"
if errorlevel 1 (
  echo FAILED. Please keep this message for diagnosis.
) else (
  echo DONE. Results: examples\engineering_case_air_quality\output
)
pause
