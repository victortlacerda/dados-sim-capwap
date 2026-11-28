"""
Perfil de solo sintético a partir do SPT e parâmetros dinâmicos (quake e damping).

1) Gera um boletim de sondagem: camadas de 1 m com tipo de solo e N_SPT.
2) Capacidade "verdadeira" pela fórmula de Décourt-Quaresma (1978, revista em 1996),
   com um fator aleatório lognormal de incerteza do modelo (assim Ru não é uma
   função determinística de N — como na vida real):
       fuste:  r_l = 10 (N/3 + 1)  [kPa],  3 <= N <= 50
       ponta:  r_p = K * N_p        [kPa],  N_p = média de N na cota da ponta, acima e abaixo
3) Parâmetros de Smith por tipo de solo (valores de referência do GRLWEAP / Rausche et al.):
       quake de fuste ~ 2,5 mm ; quake de ponta ~ D/120 (areias) a D/60 (argilas)
       damping de Smith de fuste: areia 0,16 s/m ... argila 0,65 s/m ; ponta ~ 0,50 s/m
   Cada valor recebe dispersão lognormal.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .smith import Estaca, Geometria, SoloSegmentos

# tipo: (K Décourt kPa, Js Smith s/m, divisor do quake de ponta D/x, faixa Jc Case Rausche-Goble-Likins 1985)
TIPOS = {
    "argila":         dict(K=120, Js=0.65, qd=60,  Jc=(0.60, 1.10)),
    "silte_argiloso": dict(K=200, Js=0.50, qd=80,  Jc=(0.40, 0.70)),
    "silte_arenoso":  dict(K=250, Js=0.33, qd=100, Jc=(0.20, 0.45)),
    "areia_siltosa":  dict(K=400, Js=0.25, qd=110, Jc=(0.15, 0.30)),
    "areia":          dict(K=400, Js=0.16, qd=120, Jc=(0.05, 0.20)),
}
NOMES_TIPOS = list(TIPOS)


@dataclass
class Sondagem:
    """Boletim SPT: camada i vai de i a i+1 m de profundidade."""
    N: np.ndarray          # N_SPT por metro
    tipo: list[str]        # tipo de solo por metro

    @property
    def prof(self) -> int:
        return len(self.N)


def gerar_sondagem(rng: np.random.Generator, prof: int) -> Sondagem:
    """Perfil estratificado com N crescente com a profundidade (+ ruído e lentes)."""
    tipos, N = [], []
    z = 0
    tendencia = rng.uniform(0.3, 2.0)   # golpes por metro
    N0 = rng.uniform(1, 8)
    while z < prof:
        esp = int(rng.integers(1, 7))
        t = NOMES_TIPOS[int(rng.integers(len(NOMES_TIPOS)))]
        fator = 1.0 if "argila" in t else rng.uniform(1.0, 1.6)
        for _ in range(esp):
            if z >= prof:
                break
            n = (N0 + tendencia * z) * fator * rng.lognormal(0, 0.25)
            tipos.append(t)
            N.append(int(np.clip(round(n), 1, 60)))
            z += 1
    return Sondagem(N=np.array(N), tipo=tipos)


def decourt_quaresma(estaca: Estaca, sond: Sondagem):
    """Resistência lateral por metro (N) e de ponta (N) — Décourt-Quaresma, estaca cravada (α=β=1)."""
    Lc = estaca.L_cravado
    nm = sond.prof
    z = np.arange(nm)
    comp = np.clip(np.minimum(z + 1, Lc) - z, 0, 1)       # trecho da estaca em cada metro
    Nl = np.clip(sond.N, 3, 50)
    rl = 10.0 * (Nl / 3.0 + 1.0) * 1e3                        # Pa
    Rl = rl * estaca.perimetro * comp                         # N por metro
    i = int(min(np.floor(Lc), nm - 1))
    Np = float(np.mean(sond.N[max(i - 1, 0):min(i + 2, nm)]))
    K = TIPOS[sond.tipo[i]]["K"] * 1e3
    Rp = K * Np * estaca.area_ponta
    return Rl, Rp, Np, sond.tipo[i]


def comprimento_de_projeto(estaca: Estaca, sond: Sondagem, Ru_alvo: float,
                           L_min: float = 5.0, L_max: float = 30.0) -> float:
    """Profundidade (m) em que a estaca atinge Ru_alvo (N) por Décourt-Quaresma
    — imita a obra: crava-se até a capacidade de projeto (ou até L_max)."""
    from dataclasses import replace
    for L in np.arange(L_min, min(L_max, sond.prof - 1) + 1e-9, 0.5):
        e = replace(estaca, L_cravado=float(L), L=float(L) + estaca.sobra)
        Rl, Rp, _, _ = decourt_quaresma(e, sond)
        if Rl.sum() + Rp >= Ru_alvo:
            return float(L)
    return float(min(L_max, sond.prof - 1))


@dataclass
class SoloCamadas:
    """Solo por metro (verdade de campo) + parâmetros de Smith."""
    Rl: np.ndarray       # resistência lateral por metro (N)
    q_l: np.ndarray      # quake de fuste por metro (m)
    J_l: np.ndarray      # damping de Smith de fuste por metro (s/m)
    Rp: float
    q_p: float
    J_p: float
    Np: float
    tipo_ponta: str

    def para_segmentos(self, estaca: Estaca, geo: Geometria) -> SoloSegmentos:
        """Distribui o solo por metro nos segmentos (ponderando a sobreposição)."""
        z0, z1 = geo.prof_terreno(estaca)
        Ru = np.zeros(geo.n); qw = np.zeros(geo.n); Jw = np.zeros(geo.n)
        for m in range(len(self.Rl)):
            ov = np.clip(np.minimum(z1, m + 1) - np.maximum(z0, m), 0, None)  # m de sobreposição
            Ru += self.Rl[m] * ov
            qw += self.q_l[m] * self.Rl[m] * ov
            Jw += self.J_l[m] * self.Rl[m] * ov
        q = np.where(Ru > 0, qw / np.where(Ru > 0, Ru, 1), 2.5e-3)
        J = np.where(Ru > 0, Jw / np.where(Ru > 0, Ru, 1), 0.0)
        return SoloSegmentos(Ru=Ru, q=q, J=J, Ru_ponta=self.Rp, q_ponta=self.q_p, J_ponta=self.J_p)


def gerar_solo(rng: np.random.Generator, estaca: Estaca, sond: Sondagem,
               incerteza_ln: float = 0.30) -> SoloCamadas:
    Rl, Rp, Np, tipo_p = decourt_quaresma(estaca, sond)
    nm = len(Rl)
    f_modelo_l = rng.lognormal(0, incerteza_ln)                       # viés global de fuste
    Rl = Rl * f_modelo_l * rng.lognormal(0, 0.15, nm)                 # + variação camada a camada
    Rp = Rp * rng.lognormal(0, incerteza_ln)
    Js = np.array([TIPOS[t]["Js"] for t in sond.tipo]) * rng.lognormal(0, 0.25, nm)
    qs = np.clip(2.5e-3 * rng.lognormal(0, 0.30, nm), 1.0e-3, 6e-3)
    qp = np.clip(estaca.largura / TIPOS[tipo_p]["qd"] * rng.lognormal(0, 0.30), 1.0e-3, 12e-3)
    Jp = float(np.clip(0.50 * rng.lognormal(0, 0.30), 0.15, 1.5))
    return SoloCamadas(Rl=Rl, q_l=qs, J_l=Js, Rp=float(Rp), q_p=float(qp), J_p=Jp,
                       Np=Np, tipo_ponta=tipo_p)
