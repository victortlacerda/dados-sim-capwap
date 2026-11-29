@echo off
chcp 65001 >nul
cd /d "%~dp0"
set /p NPDA=Quantos golpes de PDA [20000]: 
if "%NPDA%"=="" set NPDA=20000
set /p NSPT=Quantos golpes de SPT [2000]: 
if "%NSPT%"=="" set NSPT=2000
python gerar_banco.py --n-pda %NPDA% --n-spt %NSPT%
type saida\log_execucao.txt
pause
