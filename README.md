# dados-sim-capwap — PDA/CAPWAP sintético pelo modelo de Smith

Banco de **sinais de força e velocidade** (como os do PDA) gerados pela equação da onda
discretizada de **Smith (1960)**, com quake, damping e distribuição de atrito/ponta conhecidos.
Como a resposta do solo é conhecida, ela funciona como um **"CAPWAP verdadeiro"**, contra o qual se mede:

1. o **erro do método Case** (RSP e RMX para Jc de 0 a 1);
2. um **CAPWAP simplificado** (ajuste de sinais com o mesmo modelo);
3. a relação entre a **energia** e o **N do SPT**: tanto a energia do PDA × N do perfil quanto o próprio
   ensaio SPT simulado como equação da onda (ER, N, N60).

Fundamentação: Smith (1960); Goble, Rausche & Likins (método Case e CAPWAP, 1975–1985);
Décourt & Quaresma (1978) para a capacidade a partir do SPT; Odebrecht et al. (2005) para a energia no SPT.

---

## Como usar (Windows)

| arquivo | o que faz |
|---|---|
| `0_instalar.bat` | instala numpy, scipy, pandas, matplotlib e pytest |
| `1_exemplo_um_golpe.bat` | simula **um** golpe, imprime tudo e salva `saida/exemplo_golpe.png` |
| `2_gerar_banco.bat` | gera o banco (padrão: 20 000 golpes de PDA + 2 000 de SPT), em paralelo |
| `3_capwap_simplificado.bat` | roda o ajuste de sinais em parte do banco → `saida/capwap.csv` |
| `4_analisar.bat` | figuras F1–F6 em `saida/figuras/` e tabelas em `saida/resumo.md` |
| `5_testes.bat` | verificações físicas do modelo |
| `6_convergencia.bat` | estabilidade das estatísticas e curva de aprendizado de ML → `saida/convergencia.md` |
| `7_atualizar_github.bat` | envia as mudanças da pasta para o GitHub (na 1ª vez liga a pasta ao repositório) |
| `RODAR_TUDO.bat` | tudo acima, em sequência |

Cada geração registra tempo, nº de candidatos, simulações/s e núcleos usados em `saida/log_execucao.txt`.

Pela linha de comando: `python gerar_banco.py --help`, `python exemplo.py --semente 5` etc.

---

## O modelo

```
 pilão (v0 = √(2 g h η))
   │ cepo (mola só de compressão, restituição e)
 capacete
   │ coxim da estaca (compensado) — só no concreto
 ┌─┴─┐  ← sensores do PDA (F e v) a ~2 diâmetros do topo
 │ m │      massas m = ρ·A·dz ligadas por molas k = E·A/dz
 │ m │──╱╲╱─┤├─  solo em cada segmento:  R = Rs(u) + J·Ru·v
 │ m │          Rs: elastoplástica (sobe até Ru no quake q)
 │ … │          J·Ru·v: amortecimento de Smith viscoso (J em s/m)
 │ m │
 └─┬─┘
  ponta: mesma lei, sem tração (separa do solo)
```

- Integração explícita (Euler simplético, como Smith). O passo de tempo sai do critério de
  Gershgorin para a cadeia massa-mola (inclui a rigidez de descarga k/e² dos coxins e os
  amortecedores) e, na estaca uniforme, é exatamente o critério de Courant dt ≤ dz/c.
- Segmentos de 0,5 m (convergência verificada: < 2% em EMX, nega e Case contra dz = 0,1 m).
  No SPT usa-se dz = 0,1 m, porque o impacto do martelo de 65 kg na cabeça de bater de 4 kg tem frequência alta.
- **Medição:** F = força na mola logo abaixo do nó do sensor; v = velocidade desse nó.
  A mesma definição é usada no modo "velocidade imposta" (o coração do CAPWAP); por isso
  um ajuste com os parâmetros verdadeiros reproduz F com MQ < 1%.
- Sinais reamostrados a 10 kHz, 1024 pontos (102,4 ms, com 2 ms de pré-gatilho) e com ruído de 1% do pico.

### Incerteza no c do concreto

O concreto real tem `c_real ~ U(3400; 4300) m/s` e `E_real = ρ·c_real²`. O PDA não conhece esse valor e o
operador adota um c:

- **padrão** (50% dos casos): 4000 m/s;
- **estimada** (50% dos casos): pelo tempo da reflexão de ponta, `c_real·N(1; 0,03)`.

Os sinais salvos são os que o equipamento registraria: `F = E_adot·A·ε` (o extensômetro mede deformação)
e `Zv = (E_adot·A/c_adot)·v`. O método Case usa `c_adot` no 2L/c e o CAPWAP simplificado usa `E_adot`.
Também entram ruído de 0,3–2% do pico e uma pequena deriva da velocidade (integração do acelerômetro).
No aço, c = 5123 m/s (E 200–210 GPa).

### Emendas (pré-moldadas de concreto)

A estaca é montada a partir da ponta com elementos de 6, 8, 10 ou 12 m, e o elemento do topo é cortado.
Cada junta vira uma mola especial no lugar da mola da estaca:

| tipo | prob. | rigidez / E·A/dz | tração | folga |
|---|---|---|---|---|
| soldada boa | 60% | 0,85–1,00 | sim | 0 |
| soldada imperfeita | 25% | 0,40–0,85 | sim | 0 |
| com folga (encaixe / solda rompida) | 15% | 0,30–0,90 | **não** | 0–1 mm |

O anel metálico acrescenta 10–40 kg (para lado de 30 cm) à massa. Metade das estacas de concreto é sorteada
**sem emenda** (monolítica), em qualquer comprimento. Assim, emenda e comprimento não ficam confundidos no
banco. Uma emenda perfeita (k = 1, sem massa) dá exatamente o mesmo sinal da estaca sem emenda (testado).
O CAPWAP simplificado não modela as emendas, como acontece num ajuste de rotina.

### Amostragem para machine learning

- **36 estratos com a mesma cota:** família (concreto/tubo) × emenda (com/sem, só concreto) × solo na ponta
  (fino/intermediário/granular) × faixa de mobilização (<0,60 | 0,60–0,85 | 0,85–0,97 | ≥0,97).
  Um modelo treinado só com a distribuição "natural" veria pouquíssimos casos raros, como tubo plenamente
  mobilizado ou concreto pouco mobilizado.
- Cada candidato "mira" o estrato que mais falta: ajusta a faixa de altura de queda, a capacidade-alvo e o solo
  na cota da ponta. Quem decide o estrato é o **resultado** da simulação (aceitação/rejeição), cerca de 50% de aceitação.
- **Semente por caso** (`SeedSequence([semente, id])`): o banco é reprodutível, roda em todos os núcleos e
  `reproduzir_caso(linha_do_csv)` refaz qualquer caso.
- **Divisão treino/validação/teste** (80/10/10) estratificada, na coluna `divisao`. Use sempre o mesmo teste.
- Velocidade: cerca de 24 simulações/s por núcleo. Com 20 000 casos, cerca de 40 000 candidatos, o que dá
  uns 28 min em 1 núcleo e uns 4 min em 8 núcleos.

### Como cada caso é sorteado

1. **Estaca**: pré-moldada de concreto quadrada (20–40 cm) ou tubo de aço de ponta fechada.
2. **Sondagem**: camadas de 1 m (argila, silte argiloso, silte arenoso, areia siltosa, areia) com N crescente e ruído.
3. **Comprimento**: crava-se até a capacidade de Décourt-Quaresma atingir 1,5–2,5× a carga estrutural (como na obra).
4. **Solo "verdadeiro"**: Décourt-Quaresma × fator lognormal de incerteza (σ_ln = 0,30 global, 0,15 por camada);
   quake de fuste ~2,5 mm, de ponta ~D/60 (argila) a D/120 (areia); damping de Smith de fuste 0,16 (areia)
   a 0,65 s/m (argila) e de ponta ~0,50 s/m, todos com dispersão lognormal.
5. **Martelo**: queda livre (concreto, com coxim) ou hidráulico/queda (aço), massa 0,5–2× o peso da estaca.
6. **Controle de cravação**: se a compressão passar de 0,85 fck (concreto) ou 0,9 fy (aço), a altura de
   queda é reduzida e o golpe é repetido (até 3 vezes).

---

## Arquivos gerados (`saida/`)

- **`sinais_pda.npz`**: `t` (s), `F_kN` e `Zv_kN` (n_casos × 1024, float32, já com c adotado, ruído e deriva), `id`.
- **`rotulos_pda.csv`** (`;` e vírgula decimal, abre no Excel), uma linha por golpe:
  - verdade: `Ru_kN`, `Rs_kN`, `Rp_kN`, `f_ponta`, `qs_med_mm`, `qp_mm`, `Js_med_s_m`, `Jp_s_m`, `Jc_equivalente`;
  - golpe: `EMX_J`, `ETR`, `CSX_MPa`, `TSX_MPa`, `CSB_MPa`, `DMX_mm`, `nega_mm`,
    `Ru_mob_kN` (resistência **efetivamente mobilizada**), `mobilizacao`, `CS_excede`, `TS_excede`;
  - Case: `RSP_x.x_kN` e `RMX_x.x_kN` para Jc = 0,0…1,0, `RTL_kN`, `t1_ms`, `2L_c_ms`,
    `Jc_exato_RSP` (Jc que acerta Ru) e `Jc_exato_RSP_mob` (Jc que acerta Ru mobilizado);
  - SPT: `N_ponta`, `tipo_ponta`, `N_medio_fuste`, `Ru_decourt_kN`.
- **`perfis.npz`**: matrizes [n_casos × 40 m] `N_spt`, `tipo_solo`, `Rl_kN` e [n_casos × 6] `emenda_z_m`,
  `emenda_k_fator`, `emenda_tipo` (com legendas), na mesma ordem de `id`.
- Colunas novas no CSV: `c_real_m_s`, `c_adotado_m_s`, `modo_c`, `erro_c`, `E_real_GPa`, `E_adotado_GPa`,
  `com_emenda`, `n_emendas`, `emendas_z_m`, `emendas_tipo`, `emenda_k_min`, `emenda_folga_max_mm`,
  `emenda_pior`, `estrato`, `divisao`, `semente`, `tempo_s`, `ruido_rel`, `deriva_v_m_s`.
- **`log_execucao.txt`**: tempos e contagens de cada geração.
- **`spt.csv`**: `EFV_J`, `ER`, `nega_mm`, `N_sim`, `N60`, `Fd_energia_kN`, `Ru_amostrador_kN`, sistema do martelo etc.
- **`capwap.csv`**: Ru, fração de ponta, quakes, dampings ajustados e MQ.

## Equações do método Case usadas

```
RTL     = ½[(F1 + Zv1) + (F2 − Zv2)],      t2 = t1 + 2L/c
RS(Jc)  = ½(1 − Jc)(F1 + Zv1) + ½(1 + Jc)(F2 − Zv2)
RSP: t1 = pico de velocidade      RMX: máximo varrendo t1 por 20 ms
Jc exato = (a + b − 2·Ru)/(a − b),  a = F1 + Zv1,  b = F2 − Zv2
Jc equivalente (Smith → Case) = Σ(J·Ru)/Z
```

## Verificações (`testes/`)

1. Estaca sem solo: F = Zv antes de 2L/c (erro < 2%).
2. A energia transferida não passa da energia cinética do pilão.
3. O ajuste com os parâmetros verdadeiros reproduz a força (MQ < 2%).
4. Só ponta, sem damping, plenamente mobilizada: RMX(Jc=0) ≈ Ru (erro < 8%).
5. 15 casos aleatórios: sinais finitos, 0 < ETR < 1, estaca em repouso no fim.
6. SPT: 0,3 < ER < 1 e N cresce com a resistência do amostrador.
7. Emenda perfeita = estaca sem emenda; emenda com folga gera reflexão (F ≠ Zv) em t ≈ 2z/c.
8. Com c adotado ≠ c real, a força medida escala com E_adot/E_real.

## Limitações (para escrever no artigo)

- Seção uniforme entre emendas (estacas escavadas, com fuste irregular, ficam para outro projeto);
  sem tensões residuais entre golpes.
- Sem amortecimento por radiação, sem modelo de solo com massa (Rausche) e sem gap/plug na ponta.
- Gravidade desprezada durante o golpe; o martelo é um corpo rígido.
- O "CAPWAP simplificado" ajusta só 7 parâmetros, com distribuição linear do atrito. A distribuição verdadeira
  segue o SPT, então existe **erro de modelo** (como num CAPWAP real).
- O damping de ponta tem a mesma mediana (0,5 s/m) para todos os solos. Isso pesa nas conclusões sobre
  o Jc por tipo de solo: altere `gerar_solo` em `capwap_sim/solo.py` para testar outra hipótese.
- SPT: hastes contínuas (sem as perdas nas luvas), furo sem atrito nas hastes e golpes iguais ao longo dos 30 cm.

## Estrutura

```
capwap_sim/
  smith.py               modelo de Smith (martelo ou velocidade imposta)
  solo.py                sondagem SPT, Décourt-Quaresma, quake/damping por solo
  amostragem.py          sorteio de estacas, emendas, martelos e c adotado
  case.py                método Case + EMX/CSX/DMX dos sinais
  capwap_simplificado.py ajuste de sinais (least squares)
  spt.py                 o ensaio SPT como equação da onda
  banco.py               geração dos lotes e leitura do banco
exemplo.py  gerar_banco.py  capwap_lote.py  analisar.py  convergencia.py
testes/test_modelo.py
```
