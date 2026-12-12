@echo off
cd /d "%~dp0"
start "" http://localhost:8090
python server.py --port 8090
pause
