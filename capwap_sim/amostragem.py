"""
Sorteio de estacas, emendas, martelos e da velocidade de onda adotada no PDA.

Famílias:
  - concreto: pré-moldada quadrada (lado 0,20-0,40 m), martelo de queda livre,
              cepo de madeira + coxim de compensado; pode ter EMENDAS entre elementos
  - tubo:     tubo de aço com ponta fechada, martelo de queda/hidráulico, sem coxim
              (emendas soldadas de topo no aço são tratadas como contínuas)

Incerteza no c do concreto:
  c_real ~ U(3400, 4300) m/s  ->  E_real = ρ·c_real²   (ρ = 2450 kg/m³)
  O PDA não conhece c_real; o operador adota c_adot:
    - "padrao":   valor de rotina, 4000 m/s
    - "estimada": a partir do tempo da reflexão de ponta, c_real·N(1; 0,03)
  E o equipamento calcula F = E_adot·A·ε  e  Zv = (E_adot·A/c_adot)·v, com E_adot = ρ·c_adot².
"""
from __future__ import annotations

import math
import numpy as np

from .smith import Estaca, Martelo, Emenda

RHO_CONCRETO = 2450.0
C_PADRAO_CONCRETO = 4000.0
C_ACO = 5123.0          # E = 207 GPa, ρ = 7850 (valor usual de PDA para aço)
ELEMENTOS_PM = (6.0, 8.0, 10.0, 12.0)   # comprimentos comerciais de elementos pré-moldados (m)

# tipos de emenda: (probabilidade, k_fator, transmite tração?, folga máx. em mm)
TIPOS_EMENDA = {
    "soldada_boa":       (0.60, (0.85, 1.00), True, 0.0),
    "soldada_imperfeita": (0.25, (0.40, 0.85), True, 0.0),
    "folga":             (0.15, (0.30, 0.90), False, 1.0),
}


def sortear_estaca(rng: np.random.Generator, familia: str | None = None) -> Estaca:
    familia = familia or ("concreto" if rng.random() < 0.6 else "tubo")
    L_crav = float(rng.uniform(6.0, 28.0))   # provisório: o banco recalcula pelo SPT
    sobra = float(rng.uniform(0.8, 1.5))
    if familia == "concreto":
        b = float(rng.choice([0.20, 0.23, 0.25, 0.30, 0.35, 0.40]))
        c_real = float(rng.uniform(3400.0, 4300.0))
        return Estaca(nome=f"concreto_{int(b*100)}x{int(b*100)}", L=L_crav + sobra, L_cravado=L_crav,
                      A=b * b, E=RHO_CONCRETO * c_real ** 2, rho=RHO_CONCRETO,
                      perimetro=4 * b, area_ponta=b * b, largura=b, prof_sensor=2 * b)
    D = float(rng.choice([0.273, 0.324, 0.356, 0.406, 0.508]))
    tw = float(rng.choice([0.00635, 0.0079, 0.0095, 0.0127]))
    A = math.pi * (D * tw - tw * tw)
    return Estaca(nome=f"tubo_{int(D*1000)}x{tw*1000:.1f}", L=L_crav + sobra, L_cravado=L_crav,
                  A=A, E=float(rng.uniform(200e9, 210e9)), rho=7850.0, perimetro=math.pi * D,
                  area_ponta=math.pi * D * D / 4, largura=D, prof_sensor=2 * D)


def sortear_emendas(rng: np.random.Generator, estaca: Estaca, com_emenda: bool) -> tuple:
    """
    Monta a estaca a partir da ponta com elementos de 6-12 m; o último elemento (topo) é cortado
    na cota de arrasamento. Cada junta recebe um tipo de emenda sorteado.
    com_emenda=False -> estaca monolítica (um único elemento).
    """
    if not com_emenda or estaca.familia != "concreto":
        return ()
    L = estaca.L
    z_ponta = L
    emendas = []
    acumulado = 0.0
    while True:
        elem = float(rng.choice(ELEMENTOS_PM))
        if acumulado + elem >= L - 1.0:     # o último elemento chega ao topo
            break
        acumulado += elem
        z = L - acumulado                   # profundidade da junta a partir do topo
        if z < estaca.prof_sensor + 1.0:
            break
        emendas.append(z)
    if not emendas:                         # estaca curta: força uma junta no terço médio
        emendas = [float(rng.uniform(0.35, 0.65) * L)]
    nomes = list(TIPOS_EMENDA)
    probs = np.array([TIPOS_EMENDA[t][0] for t in nomes])
    out = []
    for z in sorted(emendas):
        t = nomes[int(rng.choice(len(nomes), p=probs / probs.sum()))]
        _, (klo, khi), soldada, folga_max = TIPOS_EMENDA[t]
        out.append(Emenda(z=float(z), tipo=t, k_fator=float(rng.uniform(klo, khi)),
                          massa=float(rng.uniform(10.0, 40.0) * estaca.largura / 0.3),
                          soldada=soldada, folga=float(rng.uniform(0.0, folga_max)) / 1e3))
    return tuple(out)


def c_adotado(rng: np.random.Generator, estaca: Estaca) -> tuple[float, str]:
    """Velocidade de onda que o operador do PDA adota."""
    if estaca.familia != "concreto":
        return C_ACO, "aco_padrao"
    if rng.random() < 0.5:
        return C_PADRAO_CONCRETO, "padrao"
    return float(estaca.c * rng.normal(1.0, 0.03)), "estimada"


def sortear_martelo(rng: np.random.Generator, estaca: Estaca, faixa_h: tuple = (0.2, 1.5)) -> Martelo:
    peso_estaca = estaca.rho * estaca.A * estaca.L
    concreto = estaca.familia == "concreto"
    # faixa larga de energia para cobrir de pouca a plena mobilização
    massa = float(np.clip(peso_estaca * rng.uniform(0.4, 2.2), 1200, 9000))
    h = float(rng.uniform(*faixa_h))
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
