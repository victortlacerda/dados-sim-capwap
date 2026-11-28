@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 1/5 testes fisicos ===
python -m pytest testes -q || goto erro
echo === 2/5 exemplo ===
python exemplo.py || goto erro
echo === 3/5 banco (2000 PDA + 1000 SPT, ~10 min) ===
python gerar_banco.py || goto erro
echo === 4/5 CAPWAP simplificado (40 casos) ===
python capwap_lote.py --n 40 || goto erro
echo === 5/5 analises ===
python analisar.py || goto erro
start "" "saida\figuras"
echo Pronto.
pause
exit /b 0
:erro
echo ERRO - veja a mensagem acima.
pause
exit /b 1
