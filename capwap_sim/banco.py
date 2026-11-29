"""
Geração do banco de PDA sintético para estatística e machine learning.

Um CASO = estaca (+ emendas) + sondagem SPT + solo + martelo -> golpe -> sinais "medidos" -> Case.

Amostragem estratificada com COTAS (para o modelo de ML não aprender só o caso mais comum):
    estrato = família × emenda × classe do solo na ponta × faixa de mobilização
      família:        concreto | tubo
      emenda:         com | sem          (só concreto; o tubo é tratado como contínuo)
      solo na ponta:  fino (argila, silte argiloso) | intermediario (silte arenoso) |
                      granular (areia siltosa, areia)
      mobilização:    <0,60 | 0,60-0,85 | 0,85-0,97 | >=0,97   (Ru mobilizado / Ru)
    -> 36 estratos com a mesma cota. Família e emenda são impostas no sorteio; solo e
       mobilização são resultados, controlados por aceitação/rejeição.

Cada candidato k tem semente própria SeedSequence([semente, k]): o banco é reprodutível e
pode ser gerado em paralelo (todos os núcleos) sem mudar o resultado.

Saídas (pasta `saida/`):
  sinais_pda.npz   t (s), F_kN e Zv_kN (n_casos × 1024, float32, como o PDA registraria), id
  rotulos_pda.csv  1 linha por caso: verdade, golpe, Case, estrato, divisão treino/validação/teste
  perfis.npz       N_SPT, tipo de solo e Rl (kN) por metro [n_casos × 40] e emendas [n_casos × 6]
  spt.csv          ensaio SPT simulado
  log_execucao.txt tempos de cada geração
"""
from __future__ import annotations

import os
import time
from dataclasses import replace
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

from .smith import Estaca, discretizar, simular
from .solo import (gerar_sondagem, gerar_solo, comprimento_de_projeto, decourt_quaresma,
                   Sondagem, NOMES_TIPOS, TIPOS)
from .amostragem import sortear_estaca, sortear_emendas, sortear_martelo, c_adotado, TIPOS_EMENDA
from .case import metodo_case, grandezas_pda, jc_exato
from .spt import simular_spt

PROF_MAX = 40      # profundidade máxima dos perfis salvos (m)
EMENDAS_MAX = 6
TIPOS_EMENDA_ID = {t: i + 1 for i, t in enumerate(TIPOS_EMENDA)}   # 0 = sem emenda

CLASSE_SOLO = {"argila": "fino", "silte_argiloso": "fino", "silte_arenoso": "intermediario",
               "areia_siltosa": "granular", "areia": "granular"}
FAIXAS_MOB = [(0.0, 0.60, "<0.60"), (0.60, 0.85, "0.60-0.85"), (0.85, 0.97, "0.85-0.97"),
              (0.97, 1.01, ">=0.97")]
GRUPOS = [("concreto", True), ("concreto", False), ("tubo", False)]
TIPOS_DA_CLASSE = {"fino": ["argila", "silte_argiloso"], "intermediario": ["silte_arenoso"],
                   "granular": ["areia_siltosa", "areia"]}
# "direção" do sorteio para cada faixa-alvo de mobilização (só aumenta a taxa de aceitação;
# quem decide o estrato é o resultado da simulação):  (faixa de altura de queda, fator Ru_alvo/P_estrutural)
DIRECAO_MOB = {"<0.60": ((0.10, 0.50), (1.6, 2.8)), "0.60-0.85": ((0.25, 1.00), (1.3, 2.5)),
               "0.85-0.97": ((0.50, 1.40), (1.0, 2.2)), ">=0.97": ((0.80, 1.80), (0.7, 1.8))}


def faixa_mob(m: float) -> str:
    for lo, hi, nome in FAIXAS_MOB:
        if lo <= m < hi:
            return nome
    return FAIXAS_MOB[-1][2]


def estrato(rot) -> tuple:
    return (rot["familia"], bool(rot["com_emenda"]), CLASSE_SOLO[rot["tipo_ponta"]], faixa_mob(rot["mobilizacao"]))


def todos_estratos() -> list:
    return [(f, e, s, m[2]) for f, e in GRUPOS for s in ("fino", "intermediario", "granular") for m in FAIXAS_MOB]


# ============================================================================ um caso
def caso_pda(rng: np.random.Generator, idx: int, familia: str | None = None, com_emenda: bool | None = None,
             dz: float = 0.5, fs: float = 10_000.0, t_registro: float = 0.1024, ruido: float | None = None,
             classe_alvo: str | None = None, faixa_alvo: str | None = None):
    t_ini = time.perf_counter()
    familia = familia or ("concreto" if rng.random() < 0.6 else "tubo")
    if com_emenda is None:
        com_emenda = familia == "concreto" and rng.random() < 0.5
    est = sortear_estaca(rng, familia)
    sond = gerar_sondagem(rng, 34)
    # carga estrutural aproximada e capacidade-alvo de projeto (FS ~ 2)
    concreto = est.familia == "concreto"
    P_estr = (0.30 * 35e6 if concreto else 0.35 * 345e6) * est.A
    faixa_h, fator_Ru = DIRECAO_MOB[faixa_alvo] if faixa_alvo else ((0.2, 1.5), (1.5, 2.5))
    Ru_alvo = P_estr * rng.uniform(*fator_Ru) * rng.lognormal(0, 0.25)
    Lc = comprimento_de_projeto(est, sond, Ru_alvo)
    if classe_alvo:   # a camada da ponta (e vizinhas) passa a ser da classe-alvo
        i = int(min(np.floor(Lc), sond.prof - 1))
        t_alvo = str(rng.choice(TIPOS_DA_CLASSE[classe_alvo]))
        for j in range(max(i - 1, 0), min(i + 2, sond.prof)):
            sond.tipo[j] = t_alvo
    est = replace(est, L_cravado=Lc, L=Lc + est.sobra)
    est = replace(est, emendas=sortear_emendas(rng, est, com_emenda))
    sond = Sondagem(N=sond.N[:int(np.ceil(Lc)) + 3], tipo=sond.tipo[:int(np.ceil(Lc)) + 3])
    solo_c = gerar_solo(rng, est, sond)
    mart = sortear_martelo(rng, est, faixa_h)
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

    # ---------------- o que o PDA registra (calibração com o c ADOTADO + ruído + deriva)
    c_ad, modo_c = c_adotado(rng, est)
    E_ad = est.rho * c_ad ** 2
    Z_ad = E_ad * est.A / c_ad
    F_cal = r.F * (E_ad / est.E)                     # extensômetro: F = E_adot·A·ε
    v_cal = r.v.copy()
    deriva = rng.normal(0, 0.02)                     # m/s ao fim do registro (integração do acelerômetro)
    v_cal += deriva * np.clip(r.t, 0, None) / r.t[-1]
    nivel = float(ruido if ruido is not None else rng.uniform(0.003, 0.02))
    F_med = F_cal + rng.normal(0, nivel * np.abs(F_cal).max(), F_cal.size)
    Zv_med = Z_ad * v_cal + rng.normal(0, nivel * np.abs(Z_ad * v_cal).max(), F_cal.size)

    Ru = solo.Ru_total
    case = metodo_case(r.t, F_med, Zv_med, est.L - (geo.g + 1) * geo.dz, c_ad, Ru_verdadeiro=Ru)
    pda = grandezas_pda(r.t, F_med, Zv_med, Z_ad, est.A)

    Jc_eq = (np.sum(solo.J * solo.Ru) + solo.J_ponta * solo.Ru_ponta) / est.Z
    i_p = int(min(np.floor(est.L_cravado), sond.prof - 1))
    Rl_d, Rp_d, _, _ = decourt_quaresma(est, sond)
    ems = est.emendas
    rot = {
        "id": idx, "estaca": est.nome, "familia": est.familia,
        "L_m": est.L, "L_cravado_m": est.L_cravado, "L_sensor_m": geo.L_abaixo_sensor,
        "A_m2": est.A, "rho_kg_m3": est.rho, "perimetro_m": est.perimetro,
        "area_ponta_m2": est.area_ponta, "largura_m": est.largura, "prof_sensor_m": est.prof_sensor,
        "dz_m": geo.dz,
        # ---- velocidade de onda: real × adotada pelo PDA
        "c_real_m_s": est.c, "E_real_GPa": est.E / 1e9, "Z_real_kN_s_m": est.Z / 1e3,
        "c_adotado_m_s": c_ad, "E_adotado_GPa": E_ad / 1e9, "Z_adotado_kN_s_m": Z_ad / 1e3,
        "modo_c": modo_c, "erro_c": c_ad / est.c - 1.0,
        # ---- emendas
        "com_emenda": bool(len(ems) > 0), "n_emendas": len(ems),
        "emendas_z_m": "|".join(f"{e.z:.2f}" for e in ems),
        "emendas_tipo": "|".join(e.tipo for e in ems),
        "emenda_k_min": min((e.k_fator for e in ems), default=1.0),
        "emenda_folga_max_mm": max((e.folga * 1e3 for e in ems), default=0.0),
        "emenda_pior": (min(ems, key=lambda e: e.k_fator).tipo if ems else "nenhuma"),
        # ---- martelo / registro
        "Ru_alvo_kN": Ru_alvo / 1e3, "reducoes_altura": reducoes,
        "martelo": mart.nome, "massa_martelo_kg": mart.massa, "h_queda_m": mart.altura_queda,
        "eficiencia_queda": mart.eficiencia, "ruido_rel": nivel, "deriva_v_m_s": deriva,
        # ---- "CAPWAP verdadeiro"
        "Ru_kN": Ru / 1e3, "Rs_kN": solo.Rs_total / 1e3, "Rp_kN": solo.Ru_ponta / 1e3,
        "f_ponta": solo.Ru_ponta / Ru,
        "qs_med_mm": float(np.sum(solo.q * solo.Ru) / max(solo.Rs_total, 1e-9) * 1e3),
        "qp_mm": solo.q_ponta * 1e3,
        "Js_med_s_m": float(np.sum(solo.J * solo.Ru) / max(solo.Rs_total, 1e-9)),
        "Jp_s_m": solo.J_ponta, "Jc_equivalente": float(Jc_eq),
        # ---- SPT
        "N_ponta": solo_c.Np, "tipo_ponta": solo_c.tipo_ponta, "classe_ponta": CLASSE_SOLO[solo_c.tipo_ponta],
        "N_medio_fuste": float(np.mean(sond.N[:i_p + 1])),
        "tipo_predominante_fuste": max(set(sond.tipo[:i_p + 1]), key=sond.tipo[:i_p + 1].count),
        "Ru_decourt_kN": float((Rl_d.sum() + Rp_d) / 1e3),
    }
    rot.update(r.rotulos)
    rot.update(pda)
    rot.update(case)
    rot["mobilizacao"] = rot["Ru_mob_kN"] / rot["Ru_kN"]
    rot["faixa_mobilizacao"] = faixa_mob(rot["mobilizacao"])
    rot["Jc_exato_RSP_mob"] = jc_exato(case["a_F1+Zv1_kN"], case["b_F2-Zv2_kN"], rot["Ru_mob_kN"])
    rot["Ru_sobre_Z_m_s"] = rot["Ru_kN"] / rot["Z_real_kN_s_m"]
    lim_tr = 0.3 * 35.0 ** (2 / 3) if concreto else 0.90 * 345.0   # fct,m (NBR 6118) / 0,9 fy
    rot["CS_excede"] = bool(r.rotulos["CSmax_estaca_MPa"] > lim_comp)
    rot["TS_excede"] = bool(r.rotulos["TSX_MPa"] > lim_tr)
    rot["Jc_ref_min"], rot["Jc_ref_max"] = TIPOS[solo_c.tipo_ponta]["Jc"]
    rot["tempo_s"] = time.perf_counter() - t_ini

    perfil = np.full((3, PROF_MAX), np.nan, np.float32)
    nm = min(sond.prof, PROF_MAX)
    perfil[0, :nm] = sond.N[:nm]
    perfil[1, :nm] = [NOMES_TIPOS.index(t) for t in sond.tipo[:nm]]
    perfil[2, :nm] = solo_c.Rl[:nm] / 1e3
    em = np.zeros((3, EMENDAS_MAX), np.float32)      # z, k_fator, tipo (0 = nenhuma)
    for i, e in enumerate(ems[:EMENDAS_MAX]):
        em[:, i] = (e.z, e.k_fator, TIPOS_EMENDA_ID[e.tipo])
    return r.t, (F_med / 1e3).astype(np.float32), (Zv_med / 1e3).astype(np.float32), rot, perfil, em


def _trabalho(args):
    """Função de um processo: gera o candidato k com a semente [semente, k]."""
    semente, k, familia, com_emenda, dz, classe_alvo, faixa_alvo = args
    rng = np.random.default_rng(np.random.SeedSequence([semente, k]))
    try:
        out = caso_pda(rng, k, familia, com_emenda, dz=dz, classe_alvo=classe_alvo, faixa_alvo=faixa_alvo)
    except Exception:          # caso degenerado: descarta
        return None
    if out is None:
        return None
    out[3].update(semente=semente, classe_alvo=classe_alvo, faixa_alvo=faixa_alvo)
    return out


def reproduzir_caso(rot, dz: float = 0.5):
    """Refaz exatamente um caso a partir da sua linha no rotulos_pda.csv."""
    return _trabalho((int(rot["semente"]), int(rot["id"]), rot["familia"], bool(rot["com_emenda"]), dz,
                      rot["classe_alvo"], rot["faixa_alvo"]))


# ============================================================================ o lote
def gerar_lote_pda(n: int, semente: int = 42, pasta: str = "saida", dz: float = 0.5,
                   processos: int | None = None, fator_max: float = 8.0, mostrar: bool = True):
    os.makedirs(pasta, exist_ok=True)
    processos = processos or max(1, (os.cpu_count() or 2) - 1)
    cells = todos_estratos()
    cota = int(np.ceil(n / len(cells)))
    cont = {c: 0 for c in cells}
    aceitos = []
    rng_plano = np.random.default_rng(semente)
    t0 = time.time()
    k = 0
    candidatos = 0
    relaxado = False
    lote = 48 * processos

    def deficit_grupo(g):
        return sum(max(cota - cont[c], 0) for c in cells if (c[0], c[1]) == g)

    with ProcessPoolExecutor(max_workers=processos) as ex:
        while len(aceitos) < n:
            # plano do lote: cada candidato mira um estrato, com probabilidade ∝ ao que falta nele
            d = np.array([max(cota - cont[c], 0) for c in cells], float)
            p = d / d.sum() if d.sum() > 0 else np.ones(len(cells)) / len(cells)
            esc = rng_plano.choice(len(cells), size=lote, p=p)
            tarefas = [(semente, k + i, cells[j][0], cells[j][1], dz, cells[j][2], cells[j][3])
                       for i, j in enumerate(esc)]
            k += lote
            for out in ex.map(_trabalho, tarefas, chunksize=8):
                candidatos += 1
                if out is None:
                    continue
                c = estrato(out[3])
                aceita = cont[c] < cota                                   # cota do estrato
                if not aceita and relaxado:                               # 1º relaxamento: só o grupo
                    aceita = deficit_grupo((c[0], c[1])) > 0
                if not aceita and candidatos > 2 * fator_max * n:         # 2º: qualquer caso
                    aceita = True
                if aceita:
                    cont[c] += 1
                    aceitos.append(out)
                    if len(aceitos) >= n:
                        break
            if not relaxado and candidatos > fator_max * n:
                relaxado = True
                if mostrar:
                    print("  (estratos raros: relaxando a faixa de mobilização para completar o banco)")
            if mostrar:
                el = time.time() - t0
                print(f"  PDA {len(aceitos):>7}/{n}  candidatos {candidatos:>7}  "
                      f"({el:.0f} s, {candidatos/el:.1f} sim/s)")

    # ------------------------------------------------------------------ salvar
    t = aceitos[0][0]
    rots = [o[3] for o in aceitos]
    df = pd.DataFrame(rots)
    df["estrato"] = ["/".join([r["familia"], "com_emenda" if r["com_emenda"] else "sem_emenda",
                               r["classe_ponta"], r["faixa_mobilizacao"]]) for r in rots]
    # divisão treino/validação/teste estratificada (80/10/10)
    rng_div = np.random.default_rng(semente + 1)
    div = np.empty(len(df), object)
    for _, idx in df.groupby("estrato").groups.items():
        idx = rng_div.permutation(np.asarray(idx))
        nn = len(idx)
        n_val, n_te = int(round(0.1 * nn)), int(round(0.1 * nn))
        div[idx[:n_te]] = "teste"; div[idx[n_te:n_te + n_val]] = "validacao"; div[idx[n_te + n_val:]] = "treino"
    df["divisao"] = div
    np.savez_compressed(f"{pasta}/sinais_pda.npz", t=t.astype(np.float32),
                        F_kN=np.stack([o[1] for o in aceitos]), Zv_kN=np.stack([o[2] for o in aceitos]),
                        id=df["id"].to_numpy())
    np.savez_compressed(f"{pasta}/perfis.npz", id=df["id"].to_numpy(),
                        N_spt=np.stack([o[4][0] for o in aceitos]), tipo_solo=np.stack([o[4][1] for o in aceitos]),
                        Rl_kN=np.stack([o[4][2] for o in aceitos]),
                        emenda_z_m=np.stack([o[5][0] for o in aceitos]),
                        emenda_k_fator=np.stack([o[5][1] for o in aceitos]),
                        emenda_tipo=np.stack([o[5][2] for o in aceitos]),
                        legenda_tipo_solo=np.array(NOMES_TIPOS),
                        legenda_tipo_emenda=np.array(["nenhuma"] + list(TIPOS_EMENDA)))
    df.to_csv(f"{pasta}/rotulos_pda.csv", index=False, sep=";", decimal=",", encoding="utf-8-sig")
    el = time.time() - t0
    tab = df.groupby("estrato").size()
    with open(f"{pasta}/log_execucao.txt", "a", encoding="utf-8") as f:
        f.write(f"\n=== PDA  {time.strftime('%Y-%m-%d %H:%M')}\n"
                f"casos aceitos: {len(df)} | candidatos simulados: {candidatos} | processos: {processos}\n"
                f"tempo total: {el:.0f} s ({el/60:.1f} min) | {candidatos/el:.1f} simulações/s | "
                f"tempo médio por simulação (1 núcleo): {df['tempo_s'].mean():.3f} s\n"
                f"estratos: {len(tab)} (mín {tab.min()}, máx {tab.max()} casos)\n"
                f"divisão: {df['divisao'].value_counts().to_dict()}\n")
    return df


def gerar_lote_spt(n: int, semente: int = 7, pasta: str = "saida", mostrar: bool = True):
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
    el = time.time() - t0
    with open(f"{pasta}/log_execucao.txt", "a", encoding="utf-8") as f:
        f.write(f"\n=== SPT  {time.strftime('%Y-%m-%d %H:%M')}\n"
                f"golpes: {n} | tempo total: {el:.0f} s | {n/el:.1f} golpes/s\n")
    return df


# ============================================================================ leitura
def estaca_de_rotulo(rot) -> Estaca:
    """Estaca como o ANALISTA a vê (para o CAPWAP): E adotado no PDA e sem emendas."""
    return Estaca(nome=str(rot["estaca"]), L=float(rot["L_m"]), L_cravado=float(rot["L_cravado_m"]),
                  A=float(rot["A_m2"]), E=float(rot["E_adotado_GPa"]) * 1e9, rho=float(rot["rho_kg_m3"]),
                  perimetro=float(rot["perimetro_m"]), area_ponta=float(rot["area_ponta_m2"]),
                  largura=float(rot["largura_m"]), prof_sensor=float(rot["prof_sensor_m"]))


def ler_banco(pasta: str = "saida"):
    """Lê rotulos (DataFrame) e sinais (dict numpy) de um banco gerado."""
    df = pd.read_csv(f"{pasta}/rotulos_pda.csv", sep=";", decimal=",", encoding="utf-8-sig")
    sig = dict(np.load(f"{pasta}/sinais_pda.npz"))
    return df, sig
