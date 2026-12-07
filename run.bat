@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Amazon AI Ops Platform -^> http://127.0.0.1:8001
python run.py
pause
