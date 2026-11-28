"""
Sorteio de estacas, martelos e casos completos para o banco sintético.

Famílias:
  - concreto: pré-moldada quadrada (lado 0,20-0,40 m), martelo de queda livre,
              cepo de madeira + coxim de compensado (pile cushion)
  - metalica: tubo de aço com ponta fechada, martelo de queda/hidráulico, sem coxim
"""
from __future__ import annotations

import math
import numpy as np

from .smith import Estaca, Martelo


def sortear_estaca(rng: np.random.Generator, familia: str | None = None) -> Estaca:
    familia = familia or ("concreto" if rng.random() < 0.6 else "metalica")
    L_crav = float(rng.uniform(6.0, 28.0))
    sobra = float(rng.uniform(0.8, 1.5))
    if familia == "concreto":
        b = float(rng.choice([0.20, 0.23, 0.25, 0.30, 0.35, 0.40]))
        return Estaca(nome=f"concreto_{int(b*100)}x{int(b*100)}", L=L_crav + sobra, L_cravado=L_crav,
                      A=b * b, E=float(rng.uniform(30e9, 40e9)), rho=2450.0,
                      perimetro=4 * b, area_ponta=b * b, largura=b, prof_sensor=2 * b)
    D = float(rng.choice([0.273, 0.324, 0.356, 0.406, 0.508]))
    tw = float(rng.choice([0.00635, 0.0079, 0.0095, 0.0127]))
    A = math.pi * (D * tw - tw * tw)
    return Estaca(nome=f"tubo_{int(D*1000)}x{tw*1000:.1f}", L=L_crav + sobra, L_cravado=L_crav,
                  A=A, E=205e9, rho=7850.0, perimetro=math.pi * D, area_ponta=math.pi * D * D / 4,
                  largura=D, prof_sensor=2 * D)


def sortear_martelo(rng: np.random.Generator, estaca: Estaca) -> Martelo:
    peso_estaca = estaca.rho * estaca.A * estaca.L
    concreto = estaca.nome.startswith("concreto")
    # regra prática: martelo entre ~0,5 e 2x o peso da estaca (limitado)
    massa = float(np.clip(peso_estaca * rng.uniform(0.5, 2.0), 1500, 8000))
    h = float(rng.uniform(0.3, 1.2))
    eta = float(rng.uniform(0.55, 0.95)) if concreto else float(rng.uniform(0.7, 0.95))
    A_cepo = 0.25
    if concreto:
        k_cepo = rng.uniform(0.5e9, 1.5e9) * A_cepo / rng.uniform(0.15, 0.30)   # madeira
        t_cox = rng.uniform(0.05, 0.15)
        k_cox = rng.uniform(0.2e9, 0.5e9) * estaca.A / t_cox                    # compensado
        return Martelo(nome="queda_livre", massa=massa, altura_queda=h, eficiencia=eta,
                       k_cepo=float(k_cepo), e_cepo=0.8, massa_capacete=float(rng.uniform(300, 1200)),
                       k_coxim=float(k_cox), e_coxim=0.5)
    k_cepo = rng.uniform(2e9, 5e9) * A_cepo / rng.uniform(0.05, 0.15)           # micarta/alumínio
    return Martelo(nome="queda_hidraulico", massa=massa, altura_queda=h, eficiencia=eta,
                   k_cepo=float(k_cepo), e_cepo=0.8, massa_capacete=float(rng.uniform(300, 1200)),
                   k_coxim=None)
