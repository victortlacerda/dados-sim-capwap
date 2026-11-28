@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p SEM=Semente do exemplo [1]: 
if "%SEM%"=="" set SEM=1
python exemplo.py --semente %SEM%
start "" "saida\exemplo_golpe.png"
pause
