@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo Instalando dependencias (numpy, scipy, pandas, matplotlib, scikit-learn, pytest)...
python -m pip install -r requirements.txt
pause
