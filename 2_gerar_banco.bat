@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p NPDA=Quantos golpes de PDA [2000]: 
if "%NPDA%"=="" set NPDA=2000
set /p NSPT=Quantos golpes de SPT [1000]: 
if "%NSPT%"=="" set NSPT=1000
python gerar_banco.py --n-pda %NPDA% --n-spt %NSPT%
pause
