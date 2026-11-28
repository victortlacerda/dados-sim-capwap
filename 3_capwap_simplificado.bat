@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p N=Quantos casos no CAPWAP simplificado [40]: 
if "%N%"=="" set N=40
python capwap_lote.py --n %N%
pause
