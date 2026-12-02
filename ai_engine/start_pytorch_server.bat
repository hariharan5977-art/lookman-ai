@echo off
title Lookman AI - PyTorch GPU Inference Server (Lookman-AI-v1)
cd /d "%~dp0"
"%~dp0.venv\Scripts\python.exe" serve_lookman_model.py
pause
