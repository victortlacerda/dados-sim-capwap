"""
Gera o banco sintético de PDA (modelo de Smith) e do ensaio SPT.

    python gerar_banco.py                       (2000 golpes de PDA + 1000 SPT)
    python gerar_banco.py --n-pda 200 --n-spt 100 --semente 3 --pasta saida_teste

Arquivos em --pasta (padrão: saida/):
    sinais_pda.npz, rotulos_pda.csv, perfis.npz, spt.csv
CSV em padrão brasileiro (separador ';' e vírgula decimal) — abre direto no Excel.
"""
import argparse
import time

from capwap_sim.banco import gerar_lote_pda, gerar_lote_spt

ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
ap.add_argument("--n-pda", type=int, default=2000, help="nº de golpes de PDA")
ap.add_argument("--n-spt", type=int, default=1000, help="nº de golpes de SPT")
ap.add_argument("--semente", type=int, default=42)
ap.add_argument("--pasta", default="saida")
ap.add_argument("--dz", type=float, default=0.5, help="comprimento do segmento de Smith (m)")
ap.add_argument("--ruido", type=float, default=0.01, help="ruído dos sensores (fração do pico)")
a = ap.parse_args()

t0 = time.time()
if a.n_pda > 0:
    print(f"Gerando {a.n_pda} golpes de PDA...")
    df = gerar_lote_pda(a.n_pda, semente=a.semente, pasta=a.pasta, dz=a.dz, ruido=a.ruido)
    print(f"  ok: {len(df)} casos | Ru médio {df['Ru_kN'].mean():.0f} kN | "
          f"mobilização média {100*df['mobilizacao'].mean():.0f}%")
if a.n_spt > 0:
    print(f"Gerando {a.n_spt} golpes de SPT...")
    ds = gerar_lote_spt(a.n_spt, semente=a.semente + 1000, pasta=a.pasta)
    print(f"  ok: ER médio {ds['ER'].mean():.2f}")
print(f"Concluído em {time.time() - t0:.0f} s. Arquivos em '{a.pasta}/'.")
