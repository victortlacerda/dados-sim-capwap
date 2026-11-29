"""
Modelo de Smith (1960) para a cravação de estacas: equação da onda 1D discretizada.

Ideia (Smith, 1960; Goble, Rausche & Likins, 1975-1985):
    - a estaca é cortada em segmentos de comprimento dz; cada segmento vira uma
      MASSA concentrada m = rho*A*dz, ligada à vizinha por uma MOLA k = E*A/dz;
    - o martelo é uma massa (pilão) com velocidade de impacto v0, que bate num
      cepo (coxim do martelo) -> capacete -> coxim da estaca -> topo da estaca;
    - o solo age em cada segmento com uma resistência
          R = Rs(u) + Rd(v)
      Rs: mola elastoplástica (sobe linearmente até Ru no deslocamento "quake" q)
      Rd: amortecimento de Smith viscoso, Rd = J * Ru * v   (J em s/m)
    - na ponta não há tração: se a ponta se separa do solo, R = 0.

Integração explícita no tempo (Euler simplético, como no programa original de Smith):
    a = F/m ;  v <- v + a*dt ;  u <- v*dt + u
Estável se dt < dz/c (c = sqrt(E/rho)); usamos dt = cfl * dz/c.

Convenção: deslocamento e velocidade POSITIVOS para BAIXO; força de compressão POSITIVA.

O "sensor" (par de extensômetros + acelerômetros do PDA) fica no nó `g` (perto do topo):
    força medida     F(t) = força na mola g (entre os nós g e g+1)
    velocidade medida v(t) = velocidade do nó g
Essa mesma definição é usada no modo "velocidade imposta" (o coração do CAPWAP),
então um ajuste com os parâmetros verdadeiros reproduz a força medida.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import math
import numpy as np

G = 9.81  # m/s²


# ----------------------------------------------------------------------------- dados
@dataclass
class Emenda:
    """
    Emenda entre elementos pré-moldados, modelada como uma mola especial no lugar da mola da estaca:
      - k_fator: rigidez da emenda / rigidez E·A/dz do segmento (1 = emenda perfeita)
      - massa:   massa concentrada do anel/luva metálica (kg)
      - soldada: True -> transmite tração; False -> só compressão (encaixe / solda rompida)
      - folga:   folga inicial (m): a emenda só começa a comprimir depois de fechar a folga
    """
    z: float               # profundidade a partir do topo da estaca (m)
    tipo: str = "soldada_boa"
    k_fator: float = 1.0
    massa: float = 0.0
    soldada: bool = True
    folga: float = 0.0


@dataclass
class Estaca:
    """Estaca (ou composição de hastes do SPT) uniforme."""
    nome: str
    L: float              # comprimento total (m)
    L_cravado: float      # comprimento enterrado (m)
    A: float              # área da seção resistente (m²)
    E: float              # módulo de elasticidade (Pa)
    rho: float            # massa específica (kg/m³)
    perimetro: float      # perímetro para atrito lateral (m)
    area_ponta: float     # área para resistência de ponta (m²)
    largura: float        # lado/diâmetro (m) — usado em correlações de quake
    prof_sensor: float = 0.5        # posição dos sensores abaixo do topo (m)
    massa_extra_ponta: float = 0.0  # ex.: amostrador do SPT (kg)
    emendas: tuple = ()             # tuple[Emenda, ...]

    @property
    def c(self) -> float:
        """Velocidade da onda (m/s)."""
        return math.sqrt(self.E / self.rho)

    @property
    def Z(self) -> float:
        """Impedância Z = E*A/c (N·s/m)."""
        return self.E * self.A / self.c

    @property
    def familia(self) -> str:
        return self.nome.split("_")[0]

    @property
    def sobra(self) -> float:
        """Trecho fora do terreno (m)."""
        return self.L - self.L_cravado


@dataclass
class Martelo:
    """Martelo + sistema de amortecimento (cepo, capacete, coxim)."""
    nome: str
    massa: float               # massa do pilão (kg)
    altura_queda: float        # altura de queda (m)
    eficiencia: float          # η: fração da energia potencial que vira cinética no impacto
    k_cepo: float              # rigidez do coxim do martelo (cepo) (N/m)
    e_cepo: float              # coeficiente de restituição do cepo
    massa_capacete: float      # capacete / cabeça de bater (kg)
    k_coxim: float | None = None  # rigidez do coxim da estaca (N/m); None = sem coxim
    e_coxim: float = 0.5
    capacete_solidario: bool = False  # True: capacete rosqueado (SPT), aceita tração

    @property
    def energia_nominal(self) -> float:
        """E = m g h (J)."""
        return self.massa * G * self.altura_queda

    @property
    def v_impacto(self) -> float:
        return math.sqrt(2.0 * G * self.altura_queda * self.eficiencia)


@dataclass
class SoloSegmentos:
    """Solo já distribuído nos segmentos da estaca (arrays de tamanho n_seg)."""
    Ru: np.ndarray     # resistência estática última de fuste por segmento (N)
    q: np.ndarray      # quake de fuste (m)
    J: np.ndarray      # amortecimento de Smith de fuste (s/m)
    Ru_ponta: float    # (N)
    q_ponta: float     # (m)
    J_ponta: float     # (s/m)

    @property
    def Rs_total(self) -> float:
        return float(np.sum(self.Ru))

    @property
    def Ru_total(self) -> float:
        return self.Rs_total + self.Ru_ponta


@dataclass
class Geometria:
    n: int                # nº de segmentos da estaca
    dz: float             # comprimento do segmento (m)
    z_topo: np.ndarray    # profundidade do topo de cada segmento a partir do TOPO da estaca (m)
    g: int                # índice do nó do sensor
    L_abaixo_sensor: float  # comprimento da estaca abaixo do sensor (m) -> usado no 2L/c
    j_emendas: tuple = ()   # índice da mola (entre seg j e j+1) de cada emenda

    def prof_terreno(self, estaca: Estaca):
        """Profundidade (a partir do terreno) do topo e da base de cada segmento."""
        z0 = self.z_topo - estaca.sobra
        return z0, z0 + self.dz


def discretizar(estaca: Estaca, dz_alvo: float = 0.5) -> Geometria:
    n = max(4, int(math.ceil(estaca.L / dz_alvo)))
    dz = estaca.L / n
    z_topo = np.arange(n) * dz
    # mola g está na profundidade (g+1)*dz; escolhe a mais próxima dos sensores
    g = int(min(max(round(estaca.prof_sensor / dz) - 1, 0), n - 2))
    L_abaixo = estaca.L - (g + 1) * dz
    j_em = tuple(int(min(max(round(em.z / dz) - 1, g + 1), n - 2)) for em in estaca.emendas)
    return Geometria(n=n, dz=dz, z_topo=z_topo, g=g, L_abaixo_sensor=L_abaixo, j_emendas=j_em)


# ----------------------------------------------------------------------------- solver
@dataclass
class ResultadoGolpe:
    t: np.ndarray               # tempo de saída (s), já com pré-gatilho
    F: np.ndarray               # força no sensor (N)
    v: np.ndarray               # velocidade no sensor (m/s)
    Zv: np.ndarray              # Z*v (N)
    rotulos: dict = field(default_factory=dict)
    # envoltórias ao longo da estaca (para o "CAPWAP verdadeiro")
    Fmax_ao_longo: np.ndarray | None = None
    Fmin_ao_longo: np.ndarray | None = None
    Rs_mob_seg: np.ndarray | None = None


def _passo_dt(m: np.ndarray, k: np.ndarray, ks: np.ndarray, cd: np.ndarray, cfl: float) -> float:
    """
    Passo de tempo estável (limite de Gershgorin para a cadeia massa-mola):
        ω_max² <= max_i [2(k_esq + k_dir) + k_solo] / m_i ,   dt <= 2/ω_max
    e, para os amortecedores explícitos, dt <= 2 m_i / c_i.
    Para a estaca uniforme isso dá exatamente dt <= dz/c (critério de Courant).
    """
    kk = np.zeros(m.size)
    kk[:-1] += k
    kk[1:] += k
    w2 = (2.0 * kk + ks) / m
    dt = 2.0 / math.sqrt(w2.max())
    cdm = cd / m
    if cdm.max() > 0:
        dt = min(dt, 2.0 / cdm.max())
    return cfl * dt


def _k_contato(estaca: Estaca, geo: Geometria, martelo: Martelo) -> float:
    """Mola capacete -> topo da estaca: meio segmento (2EA/dz) em série com o coxim."""
    k_meio = 2.0 * estaca.E * estaca.A / geo.dz
    if martelo.k_coxim is None:
        return k_meio
    return 1.0 / (1.0 / martelo.k_coxim + 1.0 / k_meio)


def simular(estaca: Estaca, geo: Geometria, solo: SoloSegmentos,
            martelo: Martelo | None = None,
            v_imposta: tuple[np.ndarray, np.ndarray] | None = None,
            t_registro: float = 0.1024, fs: float = 10_000.0, pre_gatilho: float = 0.002,
            t_simulacao: float | None = None, cfl: float = 0.9) -> ResultadoGolpe:
    """
    Simula UM golpe.

    Modo 1 (martelo): informe `martelo` -> gera F(t) e v(t) "medidos" no sensor.
    Modo 2 (CAPWAP):  informe `v_imposta=(t, v)` -> impõe a velocidade medida no nó do
                      sensor, modela só a estaca abaixo dele e devolve a força calculada.
    """
    if (martelo is None) == (v_imposta is None):
        raise ValueError("Use exatamente um: martelo OU v_imposta.")

    m_seg = estaca.rho * estaca.A * geo.dz
    k_seg = estaca.E * estaca.A / geo.dz
    n = geo.n
    # molas e massas da estaca (com emendas)
    m_est = np.full(n, m_seg)
    k_est = np.full(n - 1, k_seg)
    uni_est = np.zeros(n - 1, bool)
    gap_est = np.zeros(n - 1)
    for em, j in zip(estaca.emendas, geo.j_emendas):
        k_est[j] = k_seg * em.k_fator
        uni_est[j] = not em.soldada
        gap_est[j] = em.folga
        m_est[j] += 0.5 * em.massa
        m_est[j + 1] += 0.5 * em.massa

    # ---------- montagem dos nós
    if martelo is not None:
        # nós: [pilão, capacete, seg0 ... seg n-1]
        off = 2
        m = np.concatenate([[martelo.massa, martelo.massa_capacete], m_est])
        k = np.concatenate([[martelo.k_cepo, _k_contato(estaca, geo, martelo)], k_est])
        unilateral = np.concatenate([[True, not martelo.capacete_solidario], uni_est])
        gap = np.concatenate([[0.0, 0.0], gap_est])
        e = np.ones(n + 1)
        e[0] = martelo.e_cepo
        e[1] = martelo.e_coxim if martelo.k_coxim is not None else 1.0
        i_ini = 0
    else:
        # nós: [seg g ... seg n-1]  (nó 0 com velocidade imposta)
        off = -geo.g
        i_ini = geo.g
        m = m_est[geo.g:].copy()
        k = k_est[geo.g:].copy()
        unilateral = uni_est[geo.g:].copy()
        gap = gap_est[geo.g:].copy()
        e = np.ones(k.size)
    m[-1] += estaca.massa_extra_ponta

    nn = m.size
    # solo nos nós da estaca
    Ru = np.zeros(nn); q = np.ones(nn); J = np.zeros(nn)
    sl = slice(off + i_ini, off + n) if martelo is not None else slice(0, nn)
    Ru[sl] = solo.Ru[i_ini:]
    q[sl] = np.where(solo.q[i_ini:] > 0, solo.q[i_ini:], 1.0)
    J[sl] = solo.J[i_ini:]
    ks = Ru / q
    # ponta (separada, sem tração)
    Rp, qp, Jp = solo.Ru_ponta, max(solo.q_ponta, 1e-6), solo.J_ponta
    kp = Rp / qp

    ks_tot = ks.copy(); ks_tot[-1] += kp
    cd_tot = J * Ru; cd_tot[-1] += Jp * Rp
    # na descarga de um coxim a rigidez é k/e² (mais dura): entra no critério
    dt = _passo_dt(m, np.where(unilateral, k / e ** 2, k), ks_tot, cd_tot, cfl)
    if t_simulacao is None:
        dois_L_c = 2 * estaca.L / estaca.c
        t_simulacao = t_registro if v_imposta is not None else max(t_registro, 12 * dois_L_c + 0.04)
    nsteps = int(math.ceil(t_simulacao / dt))

    u = np.zeros(nn); v = np.zeros(nn)
    up = np.zeros(nn); up_p = 0.0
    cmax = np.zeros(k.size)
    e2 = e ** 2
    Rs_mob = np.zeros(nn)
    Rp_mob = 0.0

    # índices de medição
    if martelo is not None:
        v[0] = martelo.v_impacto
        i_med = off + geo.g          # nó do sensor
        j_med = off + geo.g          # mola logo abaixo do sensor
        j_estaca = slice(off, off + n - 1)  # molas internas da estaca
    else:
        tv, vv = v_imposta
        i_med, j_med = 0, 0
        j_estaca = slice(0, k.size)
        v_imp = np.interp(np.arange(nsteps + 1) * dt, tv, vv, left=0.0, right=0.0)

    F_hist = np.empty(nsteps + 1); v_hist = np.empty(nsteps + 1)
    nk_est = (j_estaca.stop - j_estaca.start)
    Fmax = np.zeros(nk_est); Fmin = np.zeros(nk_est)
    f = np.zeros(nn)
    lado_ponta = nn - 1

    def forcas_molas(u):
        c = u[:-1] - u[1:]
        Fs = k * c
        if unilateral.any():
            c = c - gap                      # folga: só comprime depois de fechar
            carregando = c >= cmax
            np.maximum(cmax, np.where(unilateral, c, 0.0), out=cmax)
            Fu = np.where(carregando, k * c, k * cmax - (k / e2) * (cmax - c))
            Fu = np.maximum(Fu, 0.0)
            Fs = np.where(unilateral, Fu, Fs)
        return Fs

    if martelo is None:
        v[0] = v_imp[0]
    for s in range(nsteps + 1):
        Fs = forcas_molas(u)
        # registro (estado no instante s*dt)
        F_hist[s] = Fs[j_med]
        v_hist[s] = v[i_med]
        Fe = Fs[j_estaca]
        np.maximum(Fmax, Fe, out=Fmax); np.minimum(Fmin, Fe, out=Fmin)
        if s == nsteps:
            break
        f[:] = 0.0
        f[:-1] -= Fs
        f[1:] += Fs
        # --- solo de fuste (elastoplástico, carga e descarga até -Ru)
        rs = ks * (u - up)
        acima = rs > Ru
        abaixo = rs < -Ru
        up = np.where(acima, u - q, np.where(abaixo, u + q, up))
        rs = np.clip(rs, -Ru, Ru)
        np.maximum(Rs_mob, rs, out=Rs_mob)
        f -= rs + J * Ru * v
        # --- ponta (sem tração)
        if Rp > 0:
            up_ = u[lado_ponta]
            rp = kp * (up_ - up_p)
            if rp > Rp:
                up_p = up_ - qp
                rp = Rp
            if rp > 0:
                Rtot = max(rp + Jp * Rp * v[lado_ponta], 0.0)
                Rp_mob = max(Rp_mob, rp)
            else:
                Rtot = 0.0
            f[lado_ponta] -= Rtot
        # --- integração
        v += f / m * dt
        if martelo is None:
            v[0] = v_imp[s + 1]
        u += v * dt

    # ---------- reamostragem para o "PDA" (fs fixo, com pré-gatilho)
    t_int = np.arange(nsteps + 1) * dt
    n_out = int(round(t_registro * fs))
    t_out = np.arange(n_out) / fs - pre_gatilho
    F_out = np.interp(t_out, t_int, F_hist, left=0.0, right=F_hist[-1])
    v_out = np.interp(t_out, t_int, v_hist, left=0.0, right=v_hist[-1])

    res = ResultadoGolpe(t=t_out, F=F_out, v=v_out, Zv=estaca.Z * v_out)
    if martelo is not None:
        Ev = np.concatenate([[0.0], np.cumsum(0.5 * (F_hist[1:] * v_hist[1:] + F_hist[:-1] * v_hist[:-1]) * dt)])
        d = np.concatenate([[0.0], np.cumsum(0.5 * (v_hist[1:] + v_hist[:-1]) * dt)])
        Rs_mob_seg = Rs_mob[off:off + n]
        res.rotulos = {
            "dt_s": dt,
            "EMX_J": float(Ev.max()),                      # energia máxima transferida ao sensor
            "E_nominal_J": martelo.energia_nominal,
            "ETR": float(Ev.max() / martelo.energia_nominal),
            "CSX_MPa": float(F_hist.max() / estaca.A / 1e6),  # compressão máx. no sensor
            "CSmax_estaca_MPa": float(Fmax.max() / estaca.A / 1e6),
            "TSX_MPa": float(-Fmin.min() / estaca.A / 1e6),   # tração máx. ao longo da estaca
            "CSB_MPa": float(Fmax[-1] / estaca.A / 1e6),      # compressão máx. perto da ponta
            "DMX_mm": float(d.max() * 1e3),                   # deslocamento máx. no sensor
            "nega_mm": float(u[-1] * 1e3),            # penetração permanente (ponta em repouso)
            "deslocamento_plastico_ponta_mm": float(up_p * 1e3),
            "v_residual_ms": float(np.abs(v[off:]).max()),
            "Rs_mob_kN": float(Rs_mob_seg.sum() / 1e3),       # fuste efetivamente mobilizado
            "Rp_mob_kN": float(Rp_mob / 1e3),
            "Ru_mob_kN": float((Rs_mob_seg.sum() + Rp_mob) / 1e3),
        }
        res.Fmax_ao_longo, res.Fmin_ao_longo, res.Rs_mob_seg = Fmax, Fmin, Rs_mob_seg
    return res
