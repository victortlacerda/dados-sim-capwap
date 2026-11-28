"""
Análises do banco para o artigo.

    python analisar.py            (lê saida/, grava saida/figuras/*.png e saida/resumo.md)

  F1  erro do método Case (RSP e RMX) × Jc, contra Ru verdadeiro e Ru mobilizado
  F2  Jc "exato" por tipo de solo na ponta × faixas clássicas (Rausche, Goble & Likins 1985)
  F3  efeito da mobilização: erro do Case × nega
  F4  energia do PDA × N_SPT (EMX, nega e golpes por 25 cm)
  F5  CAPWAP simplificado × Case × verdade (se existir saida/capwap.csv)
  F6  SPT: N × energia (ER) e a normalização N60
"""
import argparse
import os

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from capwap_sim.case import JC_PADRAO
from capwap_sim.solo import NOMES_TIPOS, TIPOS

AZUL = (21 / 255, 102 / 255, 209 / 255)
CINZA = "0.35"

ap = argparse.ArgumentParser()
ap.add_argument("--pasta", default="saida")
ap.add_argument("--mob-min", type=float, default=0.95, help="mobilização mínima p/ 'plenamente mobilizada'")
a = ap.parse_args()
P = a.pasta
FIG = f"{P}/figuras"
os.makedirs(FIG, exist_ok=True)
ler = lambda f: pd.read_csv(f"{P}/{f}", sep=";", decimal=",", encoding="utf-8-sig")
md = ["# Resumo das análises — banco sintético PDA/CAPWAP\n"]

df = ler("rotulos_pda.csv")
mob = df["mobilizacao"] >= a.mob_min
md.append(f"- Casos de PDA: **{len(df)}** ({mob.sum()} com mobilização ≥ {a.mob_min:.0%})\n")


def md_tab(d: pd.DataFrame) -> str:
    """Tabela Markdown sem depender do pacote tabulate."""
    d = d.copy()
    cols = [str(d.index.name or "")] + [str(c) for c in d.columns]
    linhas = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for i, row in d.iterrows():
        cel = [f"{x:.3g}" if isinstance(x, (float, np.floating)) else str(x) for x in row.values]
        linhas.append("| " + " | ".join([str(i)] + cel) + " |")
    return "\n".join(linhas)


def salvar(fig, nome):
    fig.tight_layout()
    fig.savefig(f"{FIG}/{nome}", dpi=150)
    plt.close(fig)
    md.append(f"\n![{nome}](figuras/{nome})\n")


# ------------------------------------------------------------------ F1 erro do Case × Jc
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5), sharey=True)
tab = []
for k, (ref, sub, titulo) in enumerate([("Ru_kN", df[mob], "RSP / Ru verdadeiro (mobilizadas)"),
                                         ("Ru_kN", df, "RSP / Ru verdadeiro (todas)"),
                                         ("Ru_mob_kN", df, "RSP / Ru mobilizado (todas)")]):
    dados = [sub[f"RSP_{j:.1f}_kN"] / sub[ref] for j in JC_PADRAO]
    bp = ax[k].boxplot(dados, positions=JC_PADRAO, widths=0.06, showfliers=False, patch_artist=True)
    for b in bp["boxes"]:
        b.set(facecolor=(*AZUL, 0.25), edgecolor=AZUL)
    ax[k].axhline(1, color=CINZA, lw=0.8, ls="--")
    ax[k].set_title(titulo, fontsize=10); ax[k].set_xlabel("Jc (Case)")
    ax[k].set_xticks(JC_PADRAO); ax[k].set_xticklabels([f"{j:.1f}" for j in JC_PADRAO], fontsize=8)
    ax[k].grid(alpha=0.3)
ax[0].set_ylabel("razão")
salvar(fig, "F1_erro_case_vs_Jc.png")

for j in JC_PADRAO:
    for nome, ref, sub in [("RSP/Ru (mob.)", "Ru_kN", df[mob]), ("RSP/Ru_mob", "Ru_mob_kN", df),
                           ("RMX/Ru (mob.)", "Ru_kN", df[mob])]:
        col = ("RSP" if nome.startswith("RSP") else "RMX") + f"_{j:.1f}_kN"
        r = sub[col] / sub[ref]
        tab.append(dict(Jc=j, razao=nome, media=r.mean(), desvio=r.std(), mediana=r.median(),
                        erro_abs_medio=(r - 1).abs().mean()))
t1 = pd.DataFrame(tab).pivot_table(index="Jc", columns="razao", values="erro_abs_medio")
md.append("\n## Erro absoluto médio |razão − 1| por Jc\n\n" + md_tab(t1.round(3)) + "\n")

# ------------------------------------------------------------------ F2 Jc exato por solo
fig, ax = plt.subplots(figsize=(9, 4.5))
dados, pos = [], []
for i, tnome in enumerate(NOMES_TIPOS):
    s = df.loc[df["tipo_ponta"] == tnome, "Jc_exato_RSP_mob"].dropna()
    s = s[(s > -1) & (s < 3)]
    dados.append(s.values if len(s) else [np.nan]); pos.append(i)
    lo, hi = TIPOS[tnome]["Jc"]
    ax.add_patch(plt.Rectangle((i - 0.4, lo), 0.8, hi - lo, color="0.85", zorder=0))
bp = ax.boxplot(dados, positions=pos, widths=0.35, showfliers=False, patch_artist=True)
for b in bp["boxes"]:
    b.set(facecolor=(*AZUL, 0.3), edgecolor=AZUL)
ax.set_xticks(pos); ax.set_xticklabels(NOMES_TIPOS)
ax.set_ylabel("Jc que acerta Ru mobilizado (RSP)")
ax.set_title("Jc exato por solo na ponta (caixas) × faixas clássicas de Rausche et al. 1985 (cinza)", fontsize=10)
ax.grid(alpha=0.3, axis="y")
salvar(fig, "F2_Jc_exato_por_solo.png")
t2 = df.groupby("tipo_ponta")["Jc_exato_RSP_mob"].describe()[["count", "25%", "50%", "75%"]]
t2["faixa_classica"] = [f"{TIPOS[i]['Jc'][0]:.2f}–{TIPOS[i]['Jc'][1]:.2f}" for i in t2.index]
md.append("\n## Jc exato (vs Ru mobilizado) por solo na ponta\n\n" + md_tab(t2.round(2)) + "\n")

# ------------------------------------------------------------------ F3 mobilização
fig, ax = plt.subplots(1, 2, figsize=(12, 4.5))
sc = ax[0].scatter(df["nega_mm"].clip(lower=0.01), df["RMX_0.5_kN"] / df["Ru_kN"], c=df["mobilizacao"],
                   cmap="Blues", vmin=0.3, vmax=1, s=10, edgecolor="0.5", lw=0.2)
ax[0].set_xscale("log"); ax[0].axhline(1, color=CINZA, ls="--", lw=0.8)
ax[0].set_xlabel("nega (mm/golpe)"); ax[0].set_ylabel("RMX(Jc=0,5) / Ru verdadeiro")
ax[0].set_title("Case subestima quando a nega é pequena (resistência não mobilizada)", fontsize=10)
plt.colorbar(sc, ax=ax[0], label="mobilização")
ax[1].scatter(df["nega_mm"].clip(lower=0.01), df["mobilizacao"], s=8, color=AZUL, alpha=0.6)
ax[1].set_xscale("log"); ax[1].set_xlabel("nega (mm/golpe)"); ax[1].set_ylabel("Ru mobilizado / Ru")
for x in ax:
    x.grid(alpha=0.3)
salvar(fig, "F3_mobilizacao_vs_nega.png")

# ------------------------------------------------------------------ F4 energia × N_SPT
fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
cor = np.where(df["familia"] == "concreto", 0, 1)
for f, c, nome in [(0, AZUL, "concreto"), (1, "0.55", "metálica")]:
    s = df[cor == f]
    ax[0].scatter(s["N_ponta"], s["EMX_J"] / 1e3, s=9, color=c, alpha=0.6, label=nome)
    ax[1].scatter(s["N_ponta"], s["nega_mm"].clip(lower=0.01), s=9, color=c, alpha=0.6, label=nome)
    ax[2].scatter(s["Ru_kN"], s["EMX_J"] / s["nega_mm"].clip(lower=0.05),
                  s=9, color=c, alpha=0.6, label=nome)
ax[0].set_xlabel("N_SPT na ponta"); ax[0].set_ylabel("EMX (kJ)")
ax[1].set_xlabel("N_SPT na ponta"); ax[1].set_ylabel("nega (mm)"); ax[1].set_yscale("log")
ax[2].set_xlabel("Ru verdadeiro (kN)"); ax[2].set_ylabel("EMX / nega (kN) — 'fórmula dinâmica' (J/mm = kN)")
ax[2].set_xscale("log"); ax[2].set_yscale("log")
lim = [df["Ru_kN"].min(), df["Ru_kN"].max()]; ax[2].plot(lim, lim, color=CINZA, ls="--", lw=0.8)
for x in ax:
    x.grid(alpha=0.3); x.legend(fontsize=8)
salvar(fig, "F4_energia_vs_NSPT.png")
corr = df[["EMX_J", "nega_mm", "N_ponta", "N_medio_fuste", "Ru_kN", "Ru_decourt_kN"]].corr(method="spearman")
md.append("\n## Correlação de Spearman (PDA × SPT)\n\n" + md_tab(corr.round(2)) + "\n")

# ------------------------------------------------------------------ F5 CAPWAP simplificado
if os.path.exists(f"{P}/capwap.csv"):
    cw = ler("capwap.csv")
    fig, ax = plt.subplots(figsize=(6.5, 6))
    ax.scatter(cw["Ru_kN"], cw["RMX_0.5_kN"], s=18, color="0.6", label="Case RMX(0,5)")
    ax.scatter(cw["Ru_kN"], cw["cw_Ru_kN"], s=18, color=AZUL, label="CAPWAP simplificado")
    m = [0, max(cw["Ru_kN"].max(), cw["cw_Ru_kN"].max()) * 1.05]
    ax.plot(m, m, color=CINZA, ls="--", lw=0.8)
    ax.set_xlabel("Ru verdadeiro (kN)"); ax.set_ylabel("Ru estimado (kN)"); ax.grid(alpha=0.3); ax.legend()
    salvar(fig, "F5_capwap_vs_case.png")
    e = lambda est, ref: ((cw[est] / cw[ref]) - 1).abs().mean()
    md.append("\n## CAPWAP simplificado × Case (erro absoluto médio)\n\n"
              f"| estimador | vs Ru verdadeiro | vs Ru mobilizado |\n|---|---|---|\n"
              f"| Case RSP(0,5) | {e('RSP_0.5_kN','Ru_kN'):.3f} | {e('RSP_0.5_kN','Ru_mob_kN'):.3f} |\n"
              f"| Case RMX(0,5) | {e('RMX_0.5_kN','Ru_kN'):.3f} | {e('RMX_0.5_kN','Ru_mob_kN'):.3f} |\n"
              f"| CAPWAP simpl. | {e('cw_Ru_kN','Ru_kN'):.3f} | {e('cw_Ru_kN','Ru_mob_kN'):.3f} |\n"
              f"\nMQ mediano: {cw['cw_MQ'].median():.3f}\n")

# ------------------------------------------------------------------ F6 SPT: energia × N
if os.path.exists(f"{P}/spt.csv"):
    sp = ler("spt.csv")
    v = sp[(sp["N_sim"] < 100) & (sp["N_sim"] > 0)]
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.5))
    for s_ in sorted(sp["sistema"].unique()):
        ax[0].hist(sp.loc[sp["sistema"] == s_, "ER"], bins=20, alpha=0.6, label=s_.replace("spt_", ""))
    ax[0].set_xlabel("ER = EFV / 478 J"); ax[0].set_ylabel("nº de golpes"); ax[0].legend(fontsize=8)
    sc = ax[1].scatter(v["Ru_amostrador_kN"], v["N_sim"], c=v["ER"], cmap="Blues", s=10, edgecolor="0.5", lw=0.2)
    plt.colorbar(sc, ax=ax[1], label="ER")
    ax[1].set_xlabel("Ru estático no amostrador (kN)"); ax[1].set_ylabel("N simulado")
    ax[1].set_xscale("log"); ax[1].set_yscale("log")
    ax[2].scatter(v["Ru_amostrador_kN"], v["Fd_energia_kN"], s=10, color=AZUL, alpha=0.6)
    lim = [v["Ru_amostrador_kN"].min(), v["Ru_amostrador_kN"].max()]
    ax[2].plot(lim, lim, color=CINZA, ls="--", lw=0.8)
    ax[2].set_xscale("log"); ax[2].set_yscale("log")
    ax[2].set_xlabel("Ru estático no amostrador (kN)"); ax[2].set_ylabel("Fd = EFV / nega (kN)")
    for x in ax:
        x.grid(alpha=0.3)
    salvar(fig, "F6_spt_energia_vs_N.png")

    # a normalização por energia reduz a dispersão de N para a mesma resistência?
    v = v.assign(lnR=np.log(v["Ru_amostrador_kN"]))
    def disp(col):
        coef = np.polyfit(v["lnR"], np.log(v[col]), 1)
        res = np.log(v[col]) - np.polyval(coef, v["lnR"])
        return res.std(), coef[0]
    dN, bN = disp("N_sim"); d60, b60 = disp("N60")
    md.append("\n## SPT: energia × N\n\n"
              f"- Golpes válidos (N < 100): {len(v)} de {len(sp)}\n"
              f"- ER médio por sistema:\n\n" + md_tab(sp.groupby("sistema")["ER"].describe()[["count", "mean", "std"]].round(3)) +
              f"\n\n- Dispersão de ln(N) em torno de ln(Ru): **N** = {dN:.3f} | **N60** = {d60:.3f} "
              f"(menor = a correção por energia explica a variação)\n"
              f"- Expoente N ∝ Ru^b: b(N) = {bN:.2f} | b(N60) = {b60:.2f}\n"
              f"- Fd/Ru mediano: {(v['Fd_energia_kN'] / v['Ru_amostrador_kN']).median():.2f} "
              f"(>1: parcela dinâmica/viscosa incluída na força de energia)\n")

with open(f"{P}/resumo.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print(f"Figuras em {FIG}/  e resumo em {P}/resumo.md")
