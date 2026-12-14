@echo off
REM Windows Task Scheduler entry point - runs the daily Rashifal job.
cd /d "%~dp0.."
"venv\Scripts\python.exe" "scheduler\rashifal_run.py"
