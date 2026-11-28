"""
Gera UM caso completo do banco (estaca + sondagem + solo + martelo -> golpe -> Case)
e salva lotes em disco.

Saídas de cada lote (pasta `saida/`):
  sinais_pda.npz   t (n_t), F (n_casos x n_t) [kN], Zv (n_casos x n_t) [kN], id
  rotulos_pda.csv  1 linha por caso: entradas (verdade), grandezas do golpe, Case p/ cada Jc
  perfis.npz       N_SPT, tipo de solo e Rs por metro de cada caso (para o "CAPWAP verdadeiro")
  spt.csv          banco do ensaio SPT simulado (energia x N)
"""
from __future__ import annotations

import time
import numpy as np
import pandas as pd

from .smith import discretizar, simular
from dataclasses import replace
from .solo import gerar_sondagem, gerar_solo, comprimento_de_projeto, decourt_quaresma, Sondagem, NOMES_TIPOS, TIPOS
from .amostragem import sortear_estaca, sortear_martelo
from .case import metodo_case, grandezas_pda, jc_exato
from .spt import simular_spt


def caso_pda(rng: np.random.Generator, idx: int, dz: float = 0.5, ruido: float = 0.01,
             fs: float = 10_000.0, t_registro: float = 0.1024):
    est = sortear_estaca(rng)
    sond = gerar_sondagem(rng, 34)
    # carga estrutural aproximada e capacidade-alvo de projeto (FS ~ 2)
    concreto = est.familia == "concreto"
    P_estr = (0.30 * 35e6 if concreto else 0.35 * 345e6) * est.A
    Ru_alvo = P_estr * rng.uniform(1.5, 2.5) * rng.lognormal(0, 0.25)
    Lc = comprimento_de_projeto(est, sond, Ru_alvo)
    est = replace(est, L_cravado=Lc, L=Lc + est.sobra)
    sond = Sondagem(N=sond.N[:int(np.ceil(Lc)) + 3], tipo=sond.tipo[:int(np.ceil(Lc)) + 3])
    solo_c = gerar_solo(rng, est, sond)
    mart = sortear_martelo(rng, est)
    geo = discretizar(est, dz)
    solo = solo_c.para_segmentos(est, geo)

    # controle de cravação: o operador reduz a altura de queda se a compressão passar do limite
    lim_comp = 0.85 * 35.0 if concreto else 0.90 * 345.0   # MPa
    reducoes = 0
    while True:
        r = simular(est, geo, solo, martelo=mart, t_registro=t_registro, fs=fs)
        if not (np.all(np.isfinite(r.F)) and np.all(np.isfinite(r.v))):
            return None
        csx = r.rotulos["CSmax_estaca_MPa"]
        if csx <= lim_comp or reducoes >= 3 or mart.altura_queda < 0.12:
            break
        mart = replace(mart, altura_queda=max(0.1, mart.altura_queda * 0.95 * (lim_comp / csx) ** 2))
        reducoes += 1

    # ruído de medição (proporcional ao pico) — o "PDA" vê isto
    F_med = r.F + rng.normal(0, ruido * np.abs(r.F).max(), r.F.size)
    Zv_med = r.Zv + rng.normal(0, ruido * np.abs(r.Zv).max(), r.Zv.size)

    Ru = solo.Ru_total
    case = metodo_case(r.t, F_med, Zv_med, geo.L_abaixo_sensor, est.c, Ru_verdadeiro=Ru)
    pda = grandezas_pda(r.t, F_med, Zv_med, est.Z, est.A)

    # damping de Case "equivalente" ao Smith (Jc = Σ J_i·Ru_i / Z)
    Jc_eq = (np.sum(solo.J * solo.Ru) + solo.J_ponta * solo.Ru_ponta) / est.Z
    i_p = int(min(np.floor(est.L_cravado), sond.prof - 1))
    Rl_d, Rp_d, _, _ = decourt_quaresma(est, sond)
    rot = {
        "id": idx, "estaca": est.nome, "familia": est.nome.split("_")[0],
        "L_m": est.L, "L_cravado_m": est.L_cravado, "L_sensor_m": geo.L_abaixo_sensor,
        "A_m2": est.A, "E_GPa": est.E / 1e9, "rho_kg_m3": est.rho, "perimetro_m": est.perimetro,
        "area_ponta_m2": est.area_ponta, "largura_m": est.largura, "prof_sensor_m": est.prof_sensor,
        "dz_m": geo.dz, "c_m_s": est.c, "Z_kN_s_m": est.Z / 1e3,
        "Ru_alvo_kN": Ru_alvo / 1e3, "reducoes_altura": reducoes,
        "martelo": mart.nome, "massa_martelo_kg": mart.massa, "h_queda_m": mart.altura_queda,
        "eficiencia_queda": mart.eficiencia,
        # ---- "CAPWAP verdadeiro" (entradas do modelo)
        "Ru_kN": Ru / 1e3, "Rs_kN": solo.Rs_total / 1e3, "Rp_kN": solo.Ru_ponta / 1e3,
        "f_ponta": solo.Ru_ponta / Ru,
        "qs_med_mm": float(np.sum(solo.q * solo.Ru) / max(solo.Rs_total, 1e-9) * 1e3),
        "qp_mm": solo.q_ponta * 1e3,
        "Js_med_s_m": float(np.sum(solo.J * solo.Ru) / max(solo.Rs_total, 1e-9)),
        "Jp_s_m": solo.J_ponta, "Jc_equivalente": float(Jc_eq),
        # ---- SPT
        "N_ponta": solo_c.Np, "tipo_ponta": solo_c.tipo_ponta,
        "N_medio_fuste": float(np.mean(sond.N[:i_p + 1])),
        "tipo_predominante_fuste": max(set(sond.tipo[:i_p + 1]), key=sond.tipo[:i_p + 1].count),
        "Ru_decourt_kN": float((Rl_d.sum() + Rp_d) / 1e3),   # sem a incerteza do modelo
    }
    rot.update(r.rotulos)
    rot.update(pda)
    rot.update(case)
    rot["mobilizacao"] = rot["Ru_mob_kN"] / rot["Ru_kN"]
    rot["Jc_exato_RSP_mob"] = jc_exato(case["a_F1+Zv1_kN"], case["b_F2-Zv2_kN"], rot["Ru_mob_kN"])
    rot["Ru_sobre_Z_m_s"] = rot["Ru_kN"] / rot["Z_kN_s_m"]
    lim_tr = 0.3 * 35.0 ** (2 / 3) if concreto else 0.90 * 345.0   # fct,m do concreto (NBR 6118) / 0,9 fy
    rot["CS_excede"] = bool(r.rotulos["CSmax_estaca_MPa"] > lim_comp)
    rot["TS_excede"] = bool(r.rotulos["TSX_MPa"] > lim_tr)
    jc_ref = TIPOS[solo_c.tipo_ponta]["Jc"]
    rot["Jc_ref_min"], rot["Jc_ref_max"] = jc_ref
    perfil = dict(N=sond.N, tipo=np.array([NOMES_TIPOS.index(t) for t in sond.tipo]),
                  Rl_kN=solo_c.Rl / 1e3)
    return r.t, F_med / 1e3, Zv_med / 1e3, rot, perfil


def estaca_de_rotulo(rot) -> "Estaca":
    """Reconstrói a estaca a partir de uma linha do rotulos_pda.csv (para o CAPWAP)."""
    from .smith import Estaca
    return Estaca(nome=str(rot["estaca"]), L=float(rot["L_m"]), L_cravado=float(rot["L_cravado_m"]),
                  A=float(rot["A_m2"]), E=float(rot["E_GPa"]) * 1e9, rho=float(rot["rho_kg_m3"]),
                  perimetro=float(rot["perimetro_m"]), area_ponta=float(rot["area_ponta_m2"]),
                  largura=float(rot["largura_m"]), prof_sensor=float(rot["prof_sensor_m"]))


def ler_banco(pasta: str = "saida"):
    """Lê rotulos (DataFrame) e sinais (dict numpy) de um banco gerado."""
    df = pd.read_csv(f"{pasta}/rotulos_pda.csv", sep=";", decimal=",", encoding="utf-8-sig")
    sig = dict(np.load(f"{pasta}/sinais_pda.npz"))
    return df, sig


def gerar_lote_pda(n: int, semente: int = 42, pasta: str = "saida", dz: float = 0.5,
                   ruido: float = 0.01, mostrar: bool = True):
    import os
    os.makedirs(pasta, exist_ok=True)
    rng = np.random.default_rng(semente)
    Fs, Zs, rots, perfis = [], [], [], {}
    t0 = time.time()
    i = 0
    while len(rots) < n:
        out = caso_pda(rng, i, dz=dz, ruido=ruido)
        i += 1
        if out is None:
            continue
        t, F, Zv, rot, perfil = out
        Fs.append(F); Zs.append(Zv); rots.append(rot)
        for k, val in perfil.items():
            perfis[f"{rot['id']}_{k}"] = val
        if mostrar and len(rots) % max(1, n // 20) == 0:
            print(f"  PDA {len(rots):>6}/{n}  ({time.time() - t0:.0f} s)")
    np.savez_compressed(f"{pasta}/sinais_pda.npz", t=t, F_kN=np.array(Fs, np.float32),
                        Zv_kN=np.array(Zs, np.float32), id=np.array([r["id"] for r in rots]))
    np.savez_compressed(f"{pasta}/perfis.npz", **perfis)
    df = pd.DataFrame(rots)
    df.to_csv(f"{pasta}/rotulos_pda.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    return df


def gerar_lote_spt(n: int, semente: int = 7, pasta: str = "saida", mostrar: bool = True):
    import os
    os.makedirs(pasta, exist_ok=True)
    rng = np.random.default_rng(semente)
    rots = []
    t0 = time.time()
    for i in range(n):
        _, rot = simular_spt(rng)
        rot["id"] = i
        rots.append(rot)
        if mostrar and (i + 1) % max(1, n // 10) == 0:
            print(f"  SPT {i + 1:>6}/{n}  ({time.time() - t0:.0f} s)")
    df = pd.DataFrame(rots)
    df.to_csv(f"{pasta}/spt.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    return df
