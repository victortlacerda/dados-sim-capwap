"""
Gera o banco sintético de PDA (modelo de Smith) e do ensaio SPT.

    python gerar_banco.py                         (20 000 golpes de PDA + 2 000 SPT)
    python gerar_banco.py --n-pda 2000 --n-spt 200 --pasta saida_teste
    python gerar_banco.py --processos 4           (padrão: nº de núcleos − 1)

Amostragem estratificada: 36 estratos (família × emenda × solo na ponta × mobilização) com a
mesma cota, divisão treino/validação/teste 80/10/10 por estrato e semente por caso
(o banco é reprodutível e não depende do nº de processos).

Arquivos em --pasta (padrão: saida/):
    sinais_pda.npz, rotulos_pda.csv, perfis.npz, spt.csv, log_execucao.txt
CSV em padrão brasileiro (separador ';' e vírgula decimal) — abre direto no Excel.
"""
import argparse
import time

from capwap_sim.banco import gerar_lote_pda, gerar_lote_spt


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--n-pda", type=int, default=20000, help="nº de golpes de PDA")
    ap.add_argument("--n-spt", type=int, default=2000, help="nº de golpes de SPT")
    ap.add_argument("--semente", type=int, default=42)
    ap.add_argument("--pasta", default="saida")
    ap.add_argument("--dz", type=float, default=0.5, help="comprimento do segmento de Smith (m)")
    ap.add_argument("--processos", type=int, default=None, help="processos em paralelo")
    a = ap.parse_args()

    t0 = time.time()
    if a.n_pda > 0:
        print(f"Gerando {a.n_pda} golpes de PDA (estratificado, em paralelo)...")
        df = gerar_lote_pda(a.n_pda, semente=a.semente, pasta=a.pasta, dz=a.dz, processos=a.processos)
        print(f"  ok: {len(df)} casos em {df['estrato'].nunique()} estratos | "
              f"Ru médio {df['Ru_kN'].mean():.0f} kN | mobilização média {100*df['mobilizacao'].mean():.0f}%")
    if a.n_spt > 0:
        print(f"Gerando {a.n_spt} golpes de SPT...")
        ds = gerar_lote_spt(a.n_spt, semente=a.semente + 1000, pasta=a.pasta)
        print(f"  ok: ER médio {ds['ER'].mean():.2f}")
    el = time.time() - t0
    print(f"Concluído em {el:.0f} s ({el/60:.1f} min). Arquivos e log_execucao.txt em '{a.pasta}/'.")


if __name__ == "__main__":      # obrigatório no Windows por causa do processamento paralelo
    main()
