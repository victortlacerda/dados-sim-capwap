"""
Método Case (Goble, Rausche & Likins — Case Western Reserve University, 1970-1975)
e grandezas do PDA calculadas apenas a partir de F(t) e Zv(t) no sensor.

Ondas no sensor:  descendente  W↓ = (F + Zv)/2 ;  ascendente  W↑ = (F - Zv)/2
Resistência total (estática + dinâmica) no instante t1:
    RTL = ½[(F1 + Zv1) + (F2 − Zv2)],   t2 = t1 + 2L/c
Separando a parcela dinâmica com o damping de Case Jc (adimensional), aplicado à
velocidade da ponta v_p = (2·W↓1 − RTL)/Z:
    RS(Jc) = RTL − Jc·(F1 + Zv1 − RTL) = ½(1−Jc)(F1+Zv1) + ½(1+Jc)(F2−Zv2)
RSP: t1 = pico de velocidade do impacto.   RMX: t1 varrido para achar o máximo.
Jc* = damping de Case que faria o RSP bater com a carga verdadeira (rótulo útil para ML).
"""
from __future__ import annotations

import numpy as np

JC_PADRAO = np.round(np.arange(0.0, 1.01, 0.1), 2)


def _integra(y, t):
    return np.concatenate([[0.0], np.cumsum(0.5 * (y[1:] + y[:-1]) * np.diff(t))])


def grandezas_pda(t, F, Zv, Z, A):
    """EMX, CSX, DMX a partir dos sinais (como o PDA faz)."""
    v = Zv / Z
    E = _integra(F * v, t)
    d = _integra(v, t)
    return {
        "EMX_sinal_J": float(E.max()),
        "CSX_sinal_MPa": float(F.max() / A / 1e6),
        "DMX_sinal_mm": float(d.max() * 1e3),
        "DFN_sinal_mm": float(d[-1] * 1e3),   # deslocamento final (≈ nega, se o registro for longo)
    }


def metodo_case(t, F, Zv, L, c, Jc=JC_PADRAO, janela_rmx=0.020, Ru_verdadeiro=None):
    """
    t, F, Zv : sinais no sensor (s, N, N);  L: comprimento abaixo do sensor (m);  c: m/s.
    Retorna dict com RSP/RMX (kN) para cada Jc, RTL, t1 e (opcional) Jc* exato.
    """
    T = 2.0 * L / c
    dtv = t[1] - t[0]
    # t1: primeiro pico de velocidade (dentro do primeiro 2L/c após o início do impacto)
    ini = int(np.argmax(Zv > 0.05 * Zv.max()))
    fim = ini + max(3, int(0.8 * T / dtv))
    i1 = ini + int(np.argmax(Zv[ini:fim]))
    t1 = t[i1]

    def ondas(t1s):
        F1 = np.interp(t1s, t, F); V1 = np.interp(t1s, t, Zv)
        F2 = np.interp(t1s + T, t, F); V2 = np.interp(t1s + T, t, Zv)
        return F1 + V1, F2 - V2

    a, b = ondas(t1)
    RTL = 0.5 * (a + b)
    out = {"t1_ms": t1 * 1e3, "2L_c_ms": T * 1e3, "RTL_kN": RTL / 1e3,
           "a_F1+Zv1_kN": a / 1e3, "b_F2-Zv2_kN": b / 1e3}
    t1s = t1 + np.arange(0.0, janela_rmx + 1e-12, dtv)
    t1s = t1s[t1s + T <= t[-1]]
    aa, bb = ondas(t1s)
    for jc in Jc:
        out[f"RSP_{jc:.1f}_kN"] = (0.5 * (1 - jc) * a + 0.5 * (1 + jc) * b) / 1e3
        out[f"RMX_{jc:.1f}_kN"] = float(np.max(0.5 * (1 - jc) * aa + 0.5 * (1 + jc) * bb)) / 1e3
    if Ru_verdadeiro is not None:
        out["Jc_exato_RSP"] = jc_exato(a, b, Ru_verdadeiro)
    return out


def jc_exato(a, b, Ru):
    """Jc que faz RSP = Ru:  Jc = (a + b − 2Ru)/(a − b),  a = F1+Zv1, b = F2−Zv2."""
    den = a - b
    return float((a + b - 2.0 * Ru) / den) if abs(den) > 1e-9 else float("nan")
