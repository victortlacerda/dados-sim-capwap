"""
"CAPWAP simplificado" (didático): ajuste de sinais (signal matching) com o modelo de Smith.

Como no CAPWAP (Rausche, Goble & Likins):
  1. impõe-se a velocidade MEDIDA no nó do sensor;
  2. calcula-se a força que o modelo (estaca + solo) devolveria nesse ponto;
  3. ajustam-se os parâmetros do solo até F_calc ≈ F_medida.
Qualidade do ajuste (MQ) = Σ|F_calc − F_med| / Σ|F_med| na janela [0, 2L/c + 25 ms].

Parâmetros ajustados (7): Ru total, fração de ponta, forma da distribuição do atrito
(razão base/topo da resistência unitária, linear na profundidade), quake de fuste, quake de
ponta, damping de Smith de fuste e de ponta. A distribuição "verdadeira" do banco segue as
camadas do SPT, então este ajuste tem ERRO DE MODELO — como um CAPWAP real.
"""
from __future__ import annotations

import numpy as np
from scipy.optimize import least_squares

from .smith import Estaca, Geometria, SoloSegmentos, simular

#            Ru(kN)  f_ponta  forma  qs(mm) qp(mm)  Js    Jp
LIM_INF = np.array([50.0, 0.02, 0.2, 0.8, 0.8, 0.05, 0.05])
LIM_SUP = np.array([12000.0, 0.95, 6.0, 8.0, 15.0, 1.5, 2.0])
LOG = np.array([True, False, True, True, True, True, True])
NOMES = ["Ru_kN", "f_ponta", "forma_atrito", "qs_mm", "qp_mm", "Js_s_m", "Jp_s_m"]


def _de_normal(p):
    lo, hi = LIM_INF.copy(), LIM_SUP.copy()
    x = np.where(LOG, np.exp(np.log(lo) + p * (np.log(hi) - np.log(lo))), lo + p * (hi - lo))
    return x


def _para_normal(x):
    x = np.clip(x, LIM_INF * 1.0001, LIM_SUP * 0.9999)
    return np.where(LOG, (np.log(x) - np.log(LIM_INF)) / (np.log(LIM_SUP) - np.log(LIM_INF)),
                    (x - LIM_INF) / (LIM_SUP - LIM_INF))


def solo_parametrico(x, estaca: Estaca, geo: Geometria) -> SoloSegmentos:
    Ru, fp, forma, qs, qp, Js, Jp = x
    z0, z1 = geo.prof_terreno(estaca)
    emb = np.clip(z1, 0, None) - np.clip(z0, 0, None)
    zm = np.clip(0.5 * (np.clip(z0, 0, None) + np.clip(z1, 0, None)), 0, None) / max(estaca.L_cravado, 1e-6)
    w = emb * (1.0 + (forma - 1.0) * zm)
    Rs = (1 - fp) * Ru * 1e3
    Rseg = Rs * w / w.sum() if w.sum() > 0 else w
    return SoloSegmentos(Ru=Rseg, q=np.full(geo.n, qs / 1e3), J=np.full(geo.n, Js),
                         Ru_ponta=fp * Ru * 1e3, q_ponta=qp / 1e3, J_ponta=Jp)


def ajustar(t, F, v, estaca: Estaca, geo: Geometria, x0=None, max_nfev=150, janela_extra=0.025):
    T = 2 * geo.L_abaixo_sensor / estaca.c
    w = (t >= 0) & (t <= T + janela_extra)
    t_reg = float(t[w][-1]) + 1e-4
    escala = np.abs(F[w]).max()
    tt = t[t >= 0]; vv = v[t >= 0]

    def calc(x):
        s = solo_parametrico(x, estaca, geo)
        r = simular(estaca, geo, s, v_imposta=(tt, vv), t_registro=t_reg + 0.002,
                    fs=1.0 / (t[1] - t[0]), pre_gatilho=0.002)
        return np.interp(t[w], r.t, r.F)

    def resid(p):
        return (calc(_de_normal(p)) - F[w]) / escala

    if x0 is None:
        x0 = np.array([1000.0, 0.3, 1.5, 2.5, 3.0, 0.4, 0.5])
    sol = least_squares(resid, _para_normal(np.asarray(x0, float)), bounds=(0, 1),
                        diff_step=1e-3, max_nfev=max_nfev, x_scale=1.0)
    x = _de_normal(sol.x)
    Fc = calc(x)
    MQ = float(np.abs(Fc - F[w]).sum() / np.abs(F[w]).sum())
    out = {f"cw_{k}": float(val) for k, val in zip(NOMES, x)}
    out["cw_MQ"] = MQ
    out["cw_nfev"] = int(sol.nfev)
    return out
