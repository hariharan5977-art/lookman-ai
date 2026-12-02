@echo off
title Lookman AI - ComfyUI Studio (RTX 5070 CUDA)
cd /d "%~dp0ComfyUI"
"%~dp0.venv\Scripts\python.exe" main.py --listen 127.0.0.1 --port 8188
pause
