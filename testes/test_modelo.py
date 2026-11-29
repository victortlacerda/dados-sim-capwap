"""
Verificações físicas do simulador (rodar: python -m pytest testes  ou  python testes/test_modelo.py).

1. Estaca livre: antes de 2L/c só há onda descendente => F = Z·v.
2. Energia: a energia que entra na estaca não passa da energia cinética do pilão.
3. "CAPWAP" com os parâmetros verdadeiros reproduz a força medida (MQ ~ 0).
4. Case: só ponta, sem damping, quake pequeno, plenamente mobilizada => RSP(Jc=0) ≈ Ru.
5. Banco aleatório: sinais finitos e ETR < 1.
6. SPT: ER < 1 e N cresce com a resistência do amostrador.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dataclasses import replace

from capwap_sim.smith import Estaca, Martelo, SoloSegmentos, Emenda, discretizar, simular
from capwap_sim.case import metodo_case
from capwap_sim.banco import caso_pda
from capwap_sim.spt import simular_spt


def _estaca():
    return Estaca("concreto_30x30", L=15, L_cravado=14, A=0.09, E=35e9, rho=2450,
                  perimetro=1.2, area_ponta=0.09, largura=0.3, prof_sensor=0.6)


def _martelo():
    return Martelo("queda", 3000, 0.6, 0.8, k_cepo=8e8, e_cepo=0.8, massa_capacete=600,
                   k_coxim=0.3e9 * 0.09 / 0.1, e_coxim=0.5)


def _sem_solo(n):
    return SoloSegmentos(Ru=np.zeros(n), q=np.full(n, 2.5e-3), J=np.zeros(n),
                         Ru_ponta=0.0, q_ponta=3e-3, J_ponta=0.0)


def test_onda_livre_F_igual_Zv():
    e = _estaca(); geo = discretizar(e, 0.5)
    r = simular(e, geo, _sem_solo(geo.n), martelo=_martelo())
    T = 2 * geo.L_abaixo_sensor / e.c
    w = (r.t > 0) & (r.t < 0.95 * T)
    assert np.abs(r.F - r.Zv)[w].max() / r.F.max() < 0.02


def test_energia_conservada():
    e = _estaca(); geo = discretizar(e, 0.5); m = _martelo()
    r = simular(e, geo, _sem_solo(geo.n), martelo=m)
    assert r.rotulos["EMX_J"] <= m.energia_nominal * m.eficiencia * 1.01


def test_capwap_com_parametros_verdadeiros():
    e = _estaca(); geo = discretizar(e, 0.5)
    z0, z1 = geo.prof_terreno(e)
    emb = np.clip(z1, 0, None) - np.clip(z0, 0, None)
    solo = SoloSegmentos(Ru=40e3 * emb, q=np.full(geo.n, 2.5e-3), J=np.full(geo.n, 0.3),
                         Ru_ponta=600e3, q_ponta=3e-3, J_ponta=0.5)
    r = simular(e, geo, solo, martelo=_martelo())
    rc = simular(e, geo, solo, v_imposta=(r.t, r.v))
    w = (r.t > 0) & (r.t < 0.06)
    assert np.abs(rc.F - r.F)[w].sum() / np.abs(r.F)[w].sum() < 0.02


def test_case_so_ponta():
    e = _estaca(); geo = discretizar(e, 0.25)
    Ru = 800e3
    solo = SoloSegmentos(Ru=np.zeros(geo.n), q=np.full(geo.n, 2.5e-3), J=np.zeros(geo.n),
                         Ru_ponta=Ru, q_ponta=0.5e-3, J_ponta=0.0)
    r = simular(e, geo, solo, martelo=_martelo())
    assert r.rotulos["Rp_mob_kN"] * 1e3 >= 0.99 * Ru
    c = metodo_case(r.t, r.F, r.Zv, geo.L_abaixo_sensor, e.c)
    assert abs(c["RMX_0.0_kN"] * 1e3 / Ru - 1) < 0.08


def test_banco_aleatorio_estavel():
    rng = np.random.default_rng(123)
    for i in range(15):
        out = caso_pda(rng, i)
        assert out is not None
        t, F, Zv, rot, _, _ = out
        assert np.all(np.isfinite(F)) and np.all(np.isfinite(Zv))
        assert 0 < rot["ETR"] < 1
        assert rot["v_residual_ms"] < 0.5


def _com_solo(e, geo):
    z0, z1 = geo.prof_terreno(e)
    emb = np.clip(z1, 0, None) - np.clip(z0, 0, None)
    return SoloSegmentos(Ru=30e3 * emb, q=np.full(geo.n, 2.5e-3), J=np.full(geo.n, 0.3),
                         Ru_ponta=500e3, q_ponta=3e-3, J_ponta=0.5)


def test_emenda_perfeita_nao_muda_nada():
    e = replace(_estaca(), L=24, L_cravado=23)
    geo0 = discretizar(e, 0.5)
    r0 = simular(e, geo0, _com_solo(e, geo0), martelo=_martelo())
    e1 = replace(e, emendas=(Emenda(z=12.0, k_fator=1.0, massa=0.0, soldada=True),))
    geo1 = discretizar(e1, 0.5)
    r1 = simular(e1, geo1, _com_solo(e1, geo1), martelo=_martelo())
    assert np.abs(r1.F - r0.F).max() < 1e-6 * np.abs(r0.F).max()


def test_emenda_com_folga_reflete_em_2z_c():
    """Estaca livre: emenda ruim gera onda refletida (F ≠ Zv) já em t ≈ 2z/c, antes de 2L/c."""
    e = replace(_estaca(), L=24, L_cravado=23)
    em = replace(e, emendas=(Emenda(z=10.0, tipo="folga", k_fator=0.4, massa=30.0, soldada=False, folga=0.5e-3),))
    geo = discretizar(em, 0.5)
    r = simular(em, geo, _sem_solo(geo.n), martelo=_martelo())
    z = 10.0 - (geo.g + 1) * geo.dz
    w = (r.t > 2 * z / e.c) & (r.t < 2 * geo.L_abaixo_sensor / e.c * 0.95)
    assert np.abs(r.F - r.Zv)[w].max() / r.F.max() > 0.10


def test_c_adotado_escala_os_sinais():
    """Com c adotado = c real o PDA mede o sinal verdadeiro; senão, F escala com E_adot/E_real."""
    from capwap_sim.banco import _trabalho
    o = _trabalho((1, 3, "concreto", False, 0.5, None, None))
    rot = o[3]
    assert abs(rot["E_adotado_GPa"] / rot["E_real_GPa"] - (1 + rot["erro_c"]) ** 2) < 1e-9


def test_spt():
    Ns = []
    for Ru in [2.0, 5.0, 10.0]:
        _, rot = simular_spt(np.random.default_rng(5), prof=10, Ru_kN=Ru, sistema="automatico")
        assert 0.3 < rot["ER"] < 1.0
        Ns.append(rot["N_sim"])
    assert Ns[0] < Ns[1] < Ns[2]


if __name__ == "__main__":
    for nome, f in list(globals().items()):
        if nome.startswith("test_"):
            f()
            print(f"ok  {nome}")
    print("Todos os testes passaram.")
