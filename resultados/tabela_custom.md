# Linha de base — fonte `custom`

n = 226 | respondíveis = 168 | não cobertas = 58
correta = 169 | incorreta = 40 | abstenção = 17
IC por bootstrap por fato (118 grupos)

Concordância juiz × manual (n = 48): 91.7%, κ de Cohen = 0.82

## Rótulo principal (erro = incorreta)

| Sinal | AUROC todas | AUROC respondíveis | AUROC não cobertas | AURAC |
|---|---|---|---|---|
| ES | 0.754 [0.639; 0.859] | 0.727 [0.531; 0.867] | 0.779 [0.633; 0.899] | 0.905 [0.836; 0.957] |
| ES discreta | 0.752 [0.619; 0.852] | 0.723 [0.531; 0.873] | 0.778 [0.634; 0.888] | 0.905 [0.837; 0.958] |
| Entropia naive | 0.795 [0.718; 0.867] | 0.800 [0.691; 0.886] | 0.756 [0.617; 0.885] | 0.932 [0.888; 0.964] |
| 1 − P(True) | 0.532 [0.431; 0.629] | 0.599 [0.444; 0.737] | 0.057 [0.000; 0.169] | 0.846 [0.760; 0.918] |

Acurácia sem rejeição: 0.823

## Rótulo Farquhar (erro = não correta)

| Sinal | AUROC todas | AUROC respondíveis | AUROC não cobertas | AURAC |
|---|---|---|---|---|
| ES | 0.743 [0.640; 0.824] | 0.729 [0.608; 0.835] | 0.779 [0.650; 0.893] | 0.859 [0.773; 0.920] |
| ES discreta | 0.742 [0.650; 0.822] | 0.728 [0.610; 0.834] | 0.778 [0.654; 0.901] | 0.859 [0.783; 0.920] |
| Entropia naive | 0.750 [0.670; 0.816] | 0.777 [0.682; 0.860] | 0.756 [0.607; 0.878] | 0.882 [0.824; 0.925] |
| 1 − P(True) | 0.631 [0.538; 0.722] | 0.788 [0.681; 0.893] | 0.057 [0.000; 0.163] | 0.824 [0.730; 0.895] |

Acurácia sem rejeição: 0.748

## Custo × N (rótulo principal, AUROC todas)

| N | ES | ES discreta | s/pergunta (amostras+NLI, aprox.) |
|---|---|---|---|
| 3 | 0.606 [0.497; 0.703] | 0.616 [0.520; 0.712] | 2.0 |
| 5 | 0.715 [0.609; 0.807] | 0.709 [0.599; 0.808] | 3.4 |
| 10 | 0.754 [0.636; 0.853] | 0.752 [0.633; 0.860] | 7.0 |

Tempo médio por etapa (s): resposta 2.19, amostras 6.55, p_true 0.47, nli 0.41, estados 0.43
