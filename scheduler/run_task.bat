@echo off
REM Windows Task Scheduler entry point - runs the Gita/Bhajan/Meditation scheduler.
cd /d "%~dp0.."
"venv\Scripts\python.exe" "scheduler\run.py"
