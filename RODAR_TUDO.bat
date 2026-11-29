@echo off
chcp 65001 >nul
cd /d "%~dp0"
echo === 1/6 testes fisicos ===
python -m pytest testes -q || goto erro
echo === 2/6 exemplo ===
python exemplo.py || goto erro
echo === 3/6 banco (20000 PDA + 2000 SPT) ===
python gerar_banco.py || goto erro
echo === 4/6 CAPWAP simplificado (200 casos) ===
python capwap_lote.py --n 200 || goto erro
echo === 5/6 analises ===
python analisar.py || goto erro
echo === 6/6 convergencia e curva de aprendizado ===
python convergencia.py || goto erro
type saida\log_execucao.txt
start "" "saida\figuras"
echo Pronto.
pause
exit /b 0
:erro
echo ERRO - veja a mensagem acima.
pause
exit /b 1
