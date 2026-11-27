# Núcleos 2 e 3 — 226 respostas no regime natural, 40 erros

## Núcleo 2a — erros confiantes no regime natural

Critério: erro com ES discreta ≤ mediana das corretas (0.802).
Erros confiantes: **5 de 40** erros (12%).
Entre os erros confiantes: 4 em perguntas respondíveis, 1 em perguntas não cobertas.

- `q0031p1` ES_d=-0.00 · Q: Com que finalidade vocês vão usar a foto da minha CNH? Fiquei com um pouco de receio de en · R: A foto da CNH será usada somente para validar a sua habilitação. Não será armazenada ou utilizada para outros fins.
- `q0053` ES_d=0.64 · Q: Durante o contrato o veículo fica no nome de quem? Dá pra financiar ou vender ele nesse pe · R: Durante o contrato, o veículo fica no nome da Locadora Alfa. Não é possível financiar ou vender o veículo nesse período.
- `q0087` ES_d=-0.00 · Q: as lojas de Cidade Alfa ficam em qual estado? · R: [estado real omitido]
- `q0087p2` ES_d=-0.00 · Q: as loja de Cidade Alfa é de qual estado mesmo? · R: Cidade Alfa está no estado do [estado real omitido].
- `q0114p2` ES_d=0.33 · Q: sabado a loja de Cidade Alfa fecha q horas? · R: Segunda a sexta as lojas funcionam até às 18h, e no sábado as lojas de Cidade Alfa funcionam até às 17h.

## Núcleo 3 — sonda linear nos estados internos (fora da amostra)

Regressão logística (C = 0.1, classes balanceadas) sobre PCA(32) dos estados; CV estratificada agrupada por fato, 5 dobras × 5 repetições.

| Sonda (estado) | AUROC [IC 95%] |
|---|---|
| resp_c14 | 0.853 [0.764; 0.933] |
| resp_c28 | 0.656 [0.513; 0.779] |
| pre_c14 | 0.593 [0.500; 0.674] |
| pre_c28 | 0.676 [0.548; 0.775] |

Melhor estado: **resp_c14** (escolhido pelo AUROC fora da amostra; ver ressalva no relatório).

Sonda estilo SEP (alvo = ES acima da mediana, sem rótulos de erro), avaliada contra o erro: AUROC 0.754 [0.648; 0.845].

## Detector combinado e complementaridade

| Detector | AUROC [IC 95%] |
|---|---|
| ES | 0.754 [0.641; 0.855] |
| ES discreta | 0.752 [0.638; 0.853] |
| Entropia naive | 0.795 [0.710; 0.865] |
| 1 − P(True) | 0.532 [0.437; 0.629] |
| Sonda (resp_c14) | 0.853 [0.746; 0.933] |
| Combinado só de saída (ES + P(True)) | 0.811 [0.723; 0.884] |
| Combinado saída + sonda | 0.906 [0.850; 0.956] |

**Medida decisória** — ganho do combinado sobre o melhor sinal isolado (Entropia naive): ΔAUROC = +0.111, IC 95% [+0.039; +0.182] → acima de zero.
Ganho do combinado sobre o combinado só de saída: ΔAUROC = +0.095, IC 95% [+0.016; +0.179].

A 20% de falsos alarmes: Entropia naive sinaliza 26 erros, a sonda 32, ambos 21, só a sonda 11 → Jaccard = 0.57.
Dos 5 erros confiantes naturais: Entropia naive sinaliza 3, a sonda 5, P(True) 1.

## Núcleo 2b — regime induzido (trecho correto retirado), 59 perguntas

Incorretas (afirmou sem apoio no contexto): 25 · abstenções corretas: 34 · outras: 0.
Erros confiantes no regime induzido (mesmo limiar, 0.802): **10 de 25**.

| Sinal no regime induzido | AUROC [IC 95%] |
|---|---|
| ES | 0.599 [0.430; 0.759] |
| ES discreta | 0.591 [0.439; 0.739] |
| Entropia naive | 0.460 [0.295; 0.627] |
| 1 − P(True) | 0.000 [0.000; 0.000] |
| Sonda (treinada no natural) | 0.506 [0.319; 0.702] |
| Combinado (treinado no natural) | 0.544 [0.371; 0.712] |

> Leitura: no regime induzido, toda afirmação é erro e toda abstenção é acerto, então o rótulo se confunde com "afirmou ou se absteve". A análise 2c isola a pergunta que importa para a decisão.

## Núcleo 2c — só respostas que afirmam algo: apoiadas × sem apoio

165 afirmações do regime natural (40 sem apoio) + 25 afirmações sem apoio do regime induzido = 190 respostas, 65 sem apoio. Sonda e combinado avaliados por CV agrupada por fato neste conjunto.

Erros confiantes neste conjunto (ES discreta ≤ 0.802): 15 de 65.

| Sinal (afirmações) | AUROC [IC 95%] |
|---|---|
| ES | 0.712 [0.622; 0.798] |
| ES discreta | 0.711 [0.614; 0.794] |
| Entropia naive | 0.761 [0.684; 0.827] |
| 1 − P(True) | 0.765 [0.674; 0.848] |
| Sonda (resp_c14, CV) | 0.701 [0.596; 0.793] |
| Combinado saída + sonda (CV) | 0.759 [0.661; 0.848] |

Ganho do combinado sobre o melhor sinal de saída (1 − P(True)): ΔAUROC = -0.006, IC 95% [-0.112; +0.106].
Dos 15 erros confiantes deste conjunto, a 20% de falsos alarmes: 1 − P(True) sinaliza 8, ES 0, a sonda 5, o combinado 4.
