# Robustez — natural n=226 (40 erros) · induzido n=59 (25 erros)

## R1 — P(True): o resultado depende da redação?

Reprodutibilidade: correlação entre o P(True) do experimento e o recalculado com a mesma redação = 1.000.

| Redação (sinal = 1 − P(sim)) | Natural | Induzido | Só afirmações |
|---|---|---|---|
| original | 0.532 [0.43; 0.63] | 0.000 [0.00; 0.00] | 0.765 [0.67; 0.85] |
| invertida | 0.498 [0.40; 0.59] | 0.000 [0.00; 0.00] | 0.723 [0.63; 0.81] |
| fidelidade | 0.543 [0.43; 0.65] | 0.058 [0.01; 0.12] | 0.720 [0.63; 0.81] |
| sem_contexto | 0.621 [0.50; 0.74] | 0.435 [0.27; 0.61] | 0.630 [0.54; 0.73] |

Saturação: 92% dos valores de P(True) original estão abaixo de 0,05 ou acima de 0,95.
Detector de abstenção por regra (regex), usado na política R6: concorda com o juiz em 95% das respostas do natural.

## R2 — Entropia semântica: sensibilidade ao juiz de implicação

| Juiz | ES · Natural | ES · Só afirmações | ES discreta · Natural | nº médio de classes |
|---|---|---|---|---|
| mDeBERTa estrito (original) | 0.754 [0.64; 0.85] | 0.712 [0.62; 0.80] | 0.752 | 3.83 |
| mDeBERTa relaxado | 0.752 [0.65; 0.84] | 0.729 [0.64; 0.80] | 0.749 | 2.23 |
| XLM-R large estrito | 0.761 [0.66; 0.84] | 0.735 [0.65; 0.81] | 0.756 | 2.86 |
| Entropia naive (sem agrupamento) | 0.795 | 0.761 | — | — |

## R3 — Onde está o sinal interno: AUROC da sonda por camada (fora da amostra)

Melhor camada (natural, resposta): 18 (AUROC 0.858); prompt: 20 (0.748); só afirmações: 19 (0.853). Figura: fig_camadas.png.

| Camada | 0 | 4 | 8 | 12 | 16 | 20 | 24 | 28 |
|---|---|---|---|---|---|---|---|---|
| Natural (resposta) | 0.49 | 0.73 | 0.79 | 0.78 | 0.79 | 0.77 | 0.66 | 0.58 |
| Natural (prompt) | 0.50 | 0.63 | 0.61 | 0.45 | 0.59 | 0.75 | 0.57 | 0.57 |
| Só afirmações | 0.46 | 0.71 | 0.69 | 0.70 | 0.72 | 0.84 | 0.82 | 0.70 |

**CV aninhada** (camada escolhida só com dados de treino em cada dobra): AUROC 0.769 [0.67; 0.88]; camadas escolhidas nas dobras: [20, 14, 8, 18, 8].

## R4 — Estabilidade da ES

Subamostras de 5 das 10 amostras (100 sorteios; agrupamento original restrito ao subconjunto): AUROC da ES 0.724 ± 0.021; desvio-padrão médio da ES por pergunta 0.199.
Outra semente (n=226): correlação da ES entre sementes 0.763; AUROC ES 0.754 → 0.741; naive 0.795 → 0.812; média das duas sementes: ES 0.764.

## R5 — Sonda: sensibilidade a hiperparâmetros e teste de permutação

| PCA \ C | 0.01 | 0.1 | 1 |
|---|---|---|---|
| 8 | 0.854 | 0.850 | 0.848 |
| 16 | 0.835 | 0.835 | 0.838 |
| 32 | 0.872 | 0.858 | 0.839 |
| 64 | 0.886 | 0.875 | 0.865 |

Permutação (100 embaralhamentos dos rótulos): AUROC observado 0.858; nulo 0.507 ± 0.056 (máx 0.637); p = 0.010.

## R6 — Política de decisão: erros que chegam ao cliente × carga humana

**R6a — Abstenção e erro por cobertura da base (regime natural).**

| A base tem a resposta? | n | Absteve | Abstenção desnecessária (juiz) | Afirmou e acertou | Afirmou e errou |
|---|---|---|---|---|---|
| Sim | 168 | 22 (13%) | 17 | 122 | 24 (14%) |
| Não | 58 | 48 (83%) | 0 | 1 | 9 (16%) |

**R6b — Natural + induzido (n=285, 65 erros).** Abstenções (106, 37%) vão sempre ao humano; 9 erros caem nelas. Entre as 179 afirmações há 56 erros. Cada célula: % do total de erros que chega ao cliente / carga humana (% de todas as respostas que vão ao humano), escalonando X% das afirmações mais suspeitas.

| Sinal (ordena as afirmações) | X = 0% | X = 10% | X = 20% | X = 30% | X = 40% | X = 50% |
|---|---|---|---|---|---|---|
| Aleatório (referência; média de 200 sorteios) | 86% / 37% | 77% / 44% | 69% / 50% | 61% / 56% | 51% / 62% | 43% / 69% |
| Entropia naive | 86% / 37% | 65% / 44% | 48% / 50% | 37% / 56% | 29% / 62% | 25% / 69% |
| Entropia semântica | 86% / 37% | 62% / 44% | 54% / 50% | 42% / 56% | 35% / 62% | 28% / 69% |
| 1 − P(True) original | 86% / 37% | 69% / 44% | 51% / 50% | 37% / 56% | 25% / 62% | 23% / 69% |
| Naive + (1 − P(True) original) | 86% / 37% | 65% / 44% | 45% / 50% | 35% / 56% | 32% / 62% | 23% / 69% |
| Naive + (1 − P(True) fidelidade) | 86% / 37% | 66% / 44% | 45% / 50% | 37% / 56% | 32% / 62% | 23% / 69% |

AUROC de cada sinal **só entre as afirmações** (n=179, 56 erros): Entropia naive 0.741; Entropia semântica 0.699; 1 − P(True) original 0.740; Naive + (1 − P(True) original) 0.748; Naive + (1 − P(True) fidelidade) 0.767.
Abstenções desnecessárias (juiz: a base tinha a resposta): 17 — custo humano sem ganho de segurança.
