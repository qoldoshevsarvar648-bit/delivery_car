@echo off
cd /d "%~dp0"
python -u yolo_server.py --host 0.0.0.0 --port 8765
pause
