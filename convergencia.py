"""
Quantas simulações bastam? Duas verificações para justificar o tamanho do banco no artigo.

    python convergencia.py               (lê saida/, grava saida/figuras/F9_*.png e saida/convergencia.md)

1) ESTATÍSTICAS: subamostras de 500 até o banco todo (200 reamostragens cada) das métricas
   principais (erro médio do Case, Jc exato mediano). Converge quando o intervalo 95% fica estreito.

2) CURVA DE APRENDIZADO (machine learning): um modelo de referência (gradient boosting) aprende
   ln(Ru mobilizado) a partir dos sinais F e Zv reamostrados + dados da estaca, com 500, 1000, ...
   casos de treino e é avaliado SEMPRE no mesmo conjunto de teste. Se o erro ainda cai entre
   10k e 20k, mais dados ajudam; se estabilizou, o banco é suficiente para esse modelo.
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from capwap_sim.banco import ler_banco

AZUL = (21 / 255, 102 / 255, 209 / 255)

ap = argparse.ArgumentParser()
ap.add_argument("--pasta", default="saida")
ap.add_argument("--reamostragens", type=int, default=200)
a = ap.parse_args()
os.makedirs(f"{a.pasta}/figuras", exist_ok=True)
df, sig = ler_banco(a.pasta)
N = len(df)
tam = [n for n in [500, 1000, 2000, 5000, 10000, 20000, 50000] if n < N] + [N]
rng = np.random.default_rng(0)
md = [f"# Convergência e curva de aprendizado ({N} casos)\n"]

# ------------------------------------------------------------------ 1) estatísticas
mob = (df["mobilizacao"] >= 0.95).to_numpy()
err = (df["RMX_0.6_kN"] / df["Ru_kN"] - 1).abs().to_numpy()
jce = df["Jc_exato_RSP_mob"].to_numpy()
linhas = []
for n in tam:
    m1, m2 = [], []
    for _ in range(a.reamostragens if n < N else 1):
        idx = rng.choice(N, n, replace=False) if n < N else np.arange(N)
        m1.append(np.nanmean(err[idx][mob[idx]]))
        m2.append(np.nanmedian(jce[idx]))
    linhas.append(dict(n=n, erro_case_medio=np.mean(m1), ic95_erro=np.percentile(m1, 97.5) - np.percentile(m1, 2.5),
                       Jc_exato_mediano=np.mean(m2), ic95_Jc=np.percentile(m2, 97.5) - np.percentile(m2, 2.5)))
est = pd.DataFrame(linhas)
md.append("## 1) Estabilidade das estatísticas (largura do IC 95% entre subamostras)\n\n"
          "| n | erro médio Case RMX(0,6) | largura IC95 | Jc exato mediano | largura IC95 |\n|---|---|---|---|---|\n" +
          "\n".join(f"| {r.n} | {r.erro_case_medio:.3f} | {r.ic95_erro:.3f} | {r.Jc_exato_mediano:.3f} | {r.ic95_Jc:.3f} |"
                    for r in est.itertuples()) + "\n")

# ------------------------------------------------------------------ 2) curva de aprendizado
try:
    from sklearn.ensemble import HistGradientBoostingRegressor
except ImportError:
    HistGradientBoostingRegressor = None

if HistGradientBoostingRegressor is not None and "divisao" in df:
    t = sig["t"]
    w = (t >= 0) & (t <= 0.06)
    passo = max(1, int(w.sum() // 120))
    Fr = sig["F_kN"][:, w][:, ::passo]
    Zr = sig["Zv_kN"][:, w][:, ::passo]
    esc = np.abs(Fr).max(axis=1, keepdims=True)
    X = np.hstack([Fr / esc, Zr / esc, np.log(esc),
                   df[["L_sensor_m", "c_adotado_m_s", "Z_adotado_kN_s_m", "A_m2"]].to_numpy()])
    y = np.log(df["Ru_mob_kN"].to_numpy())
    tr = np.where(df["divisao"] == "treino")[0]
    te = np.where(df["divisao"] == "teste")[0]
    tam_tr = [n for n in [500, 1000, 2000, 5000, 10000, 20000, 50000] if n < len(tr)] + [len(tr)]
    res = []
    for n in tam_tr:
        idx = rng.choice(tr, n, replace=False)
        t0 = time.time()
        mdl = HistGradientBoostingRegressor(max_iter=400, learning_rate=0.08, random_state=0).fit(X[idx], y[idx])
        p = mdl.predict(X[te])
        erro = np.abs(np.exp(p - y[te]) - 1)
        res.append(dict(n_treino=n, erro_medio=erro.mean(), erro_p90=np.percentile(erro, 90), tempo_s=time.time() - t0))
        print(f"  n_treino {n:>6}: erro médio {100*erro.mean():.1f}%  (p90 {100*np.percentile(erro, 90):.1f}%)")
    cur = pd.DataFrame(res)
    md.append("\n## 2) Curva de aprendizado — Ru mobilizado a partir dos sinais (teste fixo, "
              f"{len(te)} casos)\n\n| n treino | erro médio | erro p90 |\n|---|---|---|\n" +
              "\n".join(f"| {r.n_treino} | {100*r.erro_medio:.1f}% | {100*r.erro_p90:.1f}% |" for r in cur.itertuples()) +
              "\n\nComparação: erro médio do Case RMX(0,6) contra Ru mobilizado no mesmo teste = "
              f"{100*(df.iloc[te]['RMX_0.6_kN']/df.iloc[te]['Ru_mob_kN']-1).abs().mean():.1f}%\n")
else:
    cur = None
    md.append("\n(curva de aprendizado não feita: instale scikit-learn)\n")

# ------------------------------------------------------------------ figura
fig, ax = plt.subplots(1, 2 if cur is not None else 1, figsize=(12 if cur is not None else 6, 4.5), squeeze=False)
ax = ax[0]
ax[0].errorbar(est["n"], est["erro_case_medio"], yerr=est["ic95_erro"] / 2, color=AZUL, marker="o", capsize=3)
ax[0].set_xscale("log"); ax[0].set_xlabel("nº de casos"); ax[0].set_ylabel("erro médio do Case (± IC95/2)")
ax[0].set_title("Estabilidade da estatística", fontsize=10); ax[0].grid(alpha=0.3)
if cur is not None:
    ax[1].plot(cur["n_treino"], 100 * cur["erro_medio"], color=AZUL, marker="o", label="erro médio")
    ax[1].plot(cur["n_treino"], 100 * cur["erro_p90"], color="0.5", marker="s", ls="--", label="percentil 90")
    ax[1].set_xscale("log"); ax[1].set_xlabel("casos de treino"); ax[1].set_ylabel("erro no teste (%)")
    ax[1].set_title("Curva de aprendizado (Ru mobilizado)", fontsize=10); ax[1].grid(alpha=0.3); ax[1].legend()
fig.tight_layout()
fig.savefig(f"{a.pasta}/figuras/F9_convergencia.png", dpi=150)
md.append("\n![F9](figuras/F9_convergencia.png)\n")
with open(f"{a.pasta}/convergencia.md", "w", encoding="utf-8") as f:
    f.write("\n".join(md))
print(f"Resultado em {a.pasta}/convergencia.md e {a.pasta}/figuras/F9_convergencia.png")
