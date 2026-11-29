"""
Exemplo didático: UM golpe de PDA sintético, passo a passo.

    python exemplo.py            (semente 1)
    python exemplo.py --semente 5

Mostra a estaca, o boletim SPT, a capacidade "verdadeira", os sinais F e Zv no sensor,
o resultado do método Case para vários Jc e o ajuste do CAPWAP simplificado.
Figura salva em saida/exemplo_golpe.png
"""
import argparse
import os

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from capwap_sim.banco import caso_pda, estaca_de_rotulo
from capwap_sim.smith import discretizar
from capwap_sim.capwap_simplificado import ajustar
from capwap_sim.solo import NOMES_TIPOS

AZUL = (21 / 255, 102 / 255, 209 / 255)

ap = argparse.ArgumentParser()
ap.add_argument("--semente", type=int, default=1)
ap.add_argument("--sem-capwap", action="store_true")
ap.add_argument("--familia", choices=["concreto", "tubo"], default=None)
ap.add_argument("--emenda", action="store_true", default=None, help="força estaca com emendas (concreto)")
args = ap.parse_args()

if args.emenda and args.familia is None:
    args.familia = "concreto"          # emendas só existem nas pré-moldadas de concreto
rng = np.random.default_rng(args.semente)
out = None
while out is None:
    out = caso_pda(rng, 0, familia=args.familia, com_emenda=args.emenda)
t, F, Zv, rot, perfil_arr, _ = out
perfil = {"N": perfil_arr[0][~np.isnan(perfil_arr[0])], "tipo": perfil_arr[1][~np.isnan(perfil_arr[1])].astype(int)}

print("=" * 70)
print(f" ESTACA  {rot['estaca']}   L = {rot['L_m']:.1f} m (cravado {rot['L_cravado_m']:.1f} m)")
print(f"         c real = {rot['c_real_m_s']:.0f} m/s | c adotado no PDA = {rot['c_adotado_m_s']:.0f} m/s "
      f"({rot['modo_c']}, erro {100*rot['erro_c']:+.1f}%)   2L/c = {rot['2L_c_ms']:.1f} ms")
if rot["n_emendas"]:
    print(f"         emendas: {rot['n_emendas']} em z = {rot['emendas_z_m'].replace('|', ', ')} m "
          f"({rot['emendas_tipo'].replace('|', ', ')})")
else:
    print("         sem emendas (monolítica)")
print(f" MARTELO {rot['martelo']}  {rot['massa_martelo_kg']:.0f} kg  h = {rot['h_queda_m']:.2f} m  "
      f"(η = {rot['eficiencia_queda']:.2f})")
print("-" * 70)
print(" SOLO 'VERDADEIRO' (o que um CAPWAP perfeito devolveria)")
print(f"   Ru = {rot['Ru_kN']:.0f} kN  (fuste {rot['Rs_kN']:.0f} + ponta {rot['Rp_kN']:.0f})"
      f"   Décourt-Quaresma sem incerteza: {rot['Ru_decourt_kN']:.0f} kN")
print(f"   quake fuste {rot['qs_med_mm']:.1f} mm | ponta {rot['qp_mm']:.1f} mm   "
      f"damping Smith fuste {rot['Js_med_s_m']:.2f} | ponta {rot['Jp_s_m']:.2f} s/m")
print(f"   ponta em {rot['tipo_ponta']}  N_ponta = {rot['N_ponta']:.0f}")
print("-" * 70)
print(" GOLPE")
print(f"   EMX = {rot['EMX_J']/1e3:.1f} kJ  (ETR = {rot['ETR']:.2f})   CSX = {rot['CSX_MPa']:.1f} MPa   "
      f"TSX = {rot['TSX_MPa']:.1f} MPa")
print(f"   nega = {rot['nega_mm']:.2f} mm   DMX = {rot['DMX_mm']:.1f} mm   "
      f"Ru mobilizado = {rot['Ru_mob_kN']:.0f} kN ({100*rot['mobilizacao']:.0f}%)")
print("-" * 70)
print(" MÉTODO CASE        Jc:  " + "  ".join(f"{j:5.1f}" for j in np.arange(0, 1.01, 0.2)))
print("   RSP (kN)             " + "  ".join(f"{rot[f'RSP_{j:.1f}_kN']:5.0f}" for j in np.arange(0, 1.01, 0.2)))
print("   RMX (kN)             " + "  ".join(f"{rot[f'RMX_{j:.1f}_kN']:5.0f}" for j in np.arange(0, 1.01, 0.2)))
print(f"   Jc que acerta Ru verdadeiro: {rot['Jc_exato_RSP']:.2f}   | acerta Ru mobilizado: {rot['Jc_exato_RSP_mob']:.2f}"
      f"   | Jc 'equivalente' Σ(J·Ru)/Z: {rot['Jc_equivalente']:.2f}")

cw = None
if not args.sem_capwap:
    est = estaca_de_rotulo(rot)
    geo = discretizar(est, rot["dz_m"])
    cw = ajustar(t, F * 1e3, Zv * 1e3 / est.Z, est, geo,
                 x0=[rot["RMX_0.5_kN"], 0.3, 1.5, 2.5, 3.0, 0.4, 0.5])
    print("-" * 70)
    print(f" CAPWAP SIMPLIFICADO: Ru = {cw['cw_Ru_kN']:.0f} kN  (ponta {100*cw['cw_f_ponta']:.0f}%)  "
          f"MQ = {cw['cw_MQ']:.3f}  [{cw['cw_nfev']} simulações]")
print("=" * 70)

# ---------------------------------------------------------------- figura
os.makedirs("saida", exist_ok=True)
fig, ax = plt.subplots(1, 2, figsize=(13, 5), gridspec_kw=dict(width_ratios=[3, 1]))
a = ax[0]
a.plot(t * 1e3, F, color=AZUL, lw=1.6, label="F (força)")
a.plot(t * 1e3, Zv, color="0.25", lw=1.2, ls="--", label="Z·v (velocidade × impedância)")
t1, T = rot["t1_ms"], rot["2L_c_ms"]
for x, nome in [(t1, "t1"), (t1 + T, "t1 + 2L/c")]:
    a.axvline(x, color="0.6", lw=0.8)
    a.text(x, a.get_ylim()[1] * 0.95, " " + nome, color="0.4", fontsize=9, va="top")
a.set_xlabel("tempo (ms)"); a.set_ylabel("kN")
a.set_title(f"{rot['estaca']} — Ru = {rot['Ru_kN']:.0f} kN, RMX(0,5) = {rot['RMX_0.5_kN']:.0f} kN"
            + (f", CAPWAP simpl. = {cw['cw_Ru_kN']:.0f} kN" if cw else ""), fontsize=10)
a.set_xlim(-2, max(60, t1 + 3 * T)); a.grid(alpha=0.3); a.legend()

b = ax[1]
N = perfil["N"]; z = np.arange(len(N)) + 0.5
b.barh(z, N, height=0.9, color=[plt.cm.YlOrBr(0.25 + 0.15 * k) for k in perfil["tipo"]])
b.axhline(rot["L_cravado_m"], color=AZUL, lw=2)
for z in ([float(x) for x in str(rot["emendas_z_m"]).split("|")] if rot["n_emendas"] else []):
    zt = z - (rot["L_m"] - rot["L_cravado_m"])
    b.axhline(zt, color=AZUL, lw=1, ls=":")
    b.text(b.get_xlim()[1] * 0.98, zt - 0.2, "emenda", color=AZUL, fontsize=8, ha="right")
b.text(1, rot["L_cravado_m"] - 0.3, "ponta", color=AZUL, fontsize=9)
b.invert_yaxis(); b.set_xlabel("N_SPT"); b.set_ylabel("profundidade (m)")
b.set_title("sondagem", fontsize=10)
from matplotlib.patches import Patch
b.legend(handles=[Patch(color=plt.cm.YlOrBr(0.25 + 0.15 * k), label=n) for k, n in enumerate(NOMES_TIPOS)],
         fontsize=7, loc="upper right")
fig.tight_layout()
fig.savefig("saida/exemplo_golpe.png", dpi=150)
print("Figura: saida/exemplo_golpe.png")
