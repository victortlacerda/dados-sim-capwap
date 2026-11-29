"""
Roda o CAPWAP simplificado (ajuste de sinais) num subconjunto do banco.

    python capwap_lote.py                  (40 casos, pasta saida/)
    python capwap_lote.py --n 200

Salva saida/capwap.csv com Ru ajustado, MQ e o Ru verdadeiro para comparar com o Case.
Cada caso leva ~1 s; os sinais usados são os "medidos" (com ruído). Como um analista real,
o ajuste usa o c ADOTADO no PDA e modela a estaca SEM emendas (erro de modelo proposital).
"""
import argparse
import time

import numpy as np
import pandas as pd

from capwap_sim.banco import ler_banco, estaca_de_rotulo
from capwap_sim.smith import discretizar
from capwap_sim.capwap_simplificado import ajustar

ap = argparse.ArgumentParser()
ap.add_argument("--n", type=int, default=40)
ap.add_argument("--pasta", default="saida")
ap.add_argument("--semente", type=int, default=0)
a = ap.parse_args()

df, sig = ler_banco(a.pasta)
idx = np.random.default_rng(a.semente).choice(len(df), size=min(a.n, len(df)), replace=False)
linhas, t0 = [], time.time()
for k, i in enumerate(idx):
    rot = df.iloc[i]
    est = estaca_de_rotulo(rot)
    geo = discretizar(est, rot["dz_m"])
    t = sig["t"]; F = sig["F_kN"][i] * 1e3; v = sig["Zv_kN"][i] * 1e3 / est.Z
    cw = ajustar(t, F, v, est, geo, x0=[rot["RMX_0.5_kN"], 0.3, 1.5, 2.5, 3.0, 0.4, 0.5])
    linhas.append({"id": int(rot["id"]), "Ru_kN": rot["Ru_kN"], "Ru_mob_kN": rot["Ru_mob_kN"],
                   "f_ponta": rot["f_ponta"], "RMX_0.5_kN": rot["RMX_0.5_kN"], "RSP_0.5_kN": rot["RSP_0.5_kN"],
                   "mobilizacao": rot["mobilizacao"], "tipo_ponta": rot["tipo_ponta"],
                   "familia": rot["familia"], "com_emenda": rot["com_emenda"], "emenda_pior": rot["emenda_pior"],
                   "erro_c": rot["erro_c"], "divisao": rot["divisao"], **cw})
    print(f"  {k+1:>4}/{len(idx)}  Ru {rot['Ru_kN']:7.0f}  CAPWAP {cw['cw_Ru_kN']:7.0f}  "
          f"MQ {cw['cw_MQ']:.3f}   ({time.time()-t0:.0f} s)")
pd.DataFrame(linhas).to_csv(f"{a.pasta}/capwap.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
print(f"Salvo: {a.pasta}/capwap.csv")
