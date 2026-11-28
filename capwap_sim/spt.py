"""
O próprio ensaio SPT como problema de equação da onda (NBR 6484 / ASTM D4633).

Composição: martelo 65 kg caindo 0,75 m -> coxim de madeira -> cabeça de bater
(rosqueada na haste) -> hastes de aço (3,23 kg/m) -> amostrador Raymond na ponta.
O solo atua só no amostrador (furo revestido/limpo): resistência estática Ru_a,
quake e damping de Smith na ponta.

Para cada golpe obtemos:
  EFV   = ∫F·v dt no topo das hastes (energia que entra na haste)
  ER    = EFV / (65·9,81·0,75)          (razão de energia)
  nega  = penetração permanente do amostrador
  N_sim = 0,30 / nega                   (golpes para 30 cm, supondo golpes iguais)
  N60   = N_sim · ER / 0,60             (normalização usual)
  Fd    = EFV / nega                    (força dinâmica "de energia", Odebrecht et al. 2005, η3 = 1)
Assim dá para testar se a normalização pela energia "colapsa" N para o mesmo solo.
"""
from __future__ import annotations

import math
import numpy as np

from .smith import Estaca, Martelo, SoloSegmentos, discretizar, simular

E_SPT_NOMINAL = 65.0 * 9.81 * 0.75  # 478,2 J


def hastes(prof_amostrador: float, sobra: float = 1.2) -> Estaca:
    A = 3.23 / 7850.0                       # 4,11 cm²
    De, Di = 0.0334, 0.0243
    return Estaca(nome="hastes_spt", L=prof_amostrador + sobra, L_cravado=prof_amostrador,
                  A=A, E=205e9, rho=7850.0, perimetro=math.pi * De, area_ponta=math.pi * (0.0508 ** 2 - 0.0349 ** 2) / 4,
                  largura=0.0508, prof_sensor=0.5, massa_extra_ponta=6.5)


def martelo_spt(rng: np.random.Generator, sistema: str | None = None) -> Martelo:
    sistema = sistema or str(rng.choice(["manual_corda", "manual_pino_guia", "automatico"]))
    if sistema == "automatico":
        h, eta = rng.uniform(0.74, 0.76), rng.uniform(0.95, 1.0)
    elif sistema == "manual_pino_guia":
        h, eta = rng.uniform(0.70, 0.80), rng.uniform(0.85, 0.98)
    else:  # corda passando em roldana/sarilho
        h, eta = rng.uniform(0.68, 0.80), rng.uniform(0.65, 0.92)
    k_cepo = rng.uniform(0.8e8, 4e8)       # coxim de madeira dura do martelo
    return Martelo(nome=f"spt_{sistema}", massa=65.0, altura_queda=float(h), eficiencia=float(eta),
                   k_cepo=float(k_cepo), e_cepo=float(rng.uniform(0.6, 0.85)),
                   massa_capacete=float(rng.uniform(3.5, 4.5)), capacete_solidario=True)


def simular_spt(rng: np.random.Generator, prof: float | None = None, Ru_kN: float | None = None,
                sistema: str | None = None, fs: float = 20_000.0):
    prof = float(prof if prof is not None else rng.uniform(2.0, 30.0))
    est = hastes(prof)
    geo = discretizar(est, 0.1)
    Ru = float(Ru_kN if Ru_kN is not None else math.exp(rng.uniform(math.log(1.0), math.log(30.0)))) * 1e3
    q = float(np.clip(rng.lognormal(math.log(2.5e-3), 0.35), 0.8e-3, 8e-3))
    J = float(np.clip(rng.lognormal(math.log(0.25), 0.40), 0.05, 1.0))
    solo = SoloSegmentos(Ru=np.zeros(geo.n), q=np.full(geo.n, 2.5e-3), J=np.zeros(geo.n),
                         Ru_ponta=Ru, q_ponta=q, J_ponta=J)
    mart = martelo_spt(rng, sistema)
    r = simular(est, geo, solo, martelo=mart, t_registro=0.0512, fs=fs)
    EFV = r.rotulos["EMX_J"]
    nega = max(r.rotulos["nega_mm"], 0.0) / 1e3
    N = 0.30 / nega if nega > 0 else np.inf
    ER = EFV / E_SPT_NOMINAL
    rot = dict(prof_m=prof, sistema=mart.nome, Ru_amostrador_kN=Ru / 1e3, q_mm=q * 1e3, J_s_m=J,
               h_queda_m=mart.altura_queda, eficiencia_queda=mart.eficiencia,
               EFV_J=EFV, ER=ER, nega_mm=nega * 1e3,
               N_sim=min(N, 999.0), N60=min(N * ER / 0.60, 999.0),
               Fd_energia_kN=(EFV / nega / 1e3) if nega > 0 else np.nan,
               CSX_MPa=r.rotulos["CSX_MPa"], TSX_MPa=r.rotulos["TSX_MPa"])
    return r, rot
