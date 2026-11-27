# Verificação conservadora do Núcleo 3 (natural, n=226, 40 erros; 3 repetições × 5 dobras)

| Detector | AUROC [IC 95%] |
|---|---|
| Entropia naive | 0.795 [0.72; 0.86] |
| Sonda, camada por CV aninhada | 0.846 [0.76; 0.92] |
| Combinado (4 sinais de saída + sonda), camada por CV aninhada | 0.822 [0.74; 0.90] |
| Combinado com camada 14 fixa (pré-definida na proposta) | 0.862 [0.79; 0.92] |

ΔAUROC combinado (aninhado) − naive = +0.028, IC 95% [-0.031; +0.094] → o intervalo inclui zero.

ΔAUROC combinado (camada 14 fixa) − naive = +0.068, IC 95% [+0.009; +0.127] → acima de zero.

Camadas escolhidas nas dobras: [14, 20, 18, 8, 8, 18, 20, 20, 18, 8, 8, 18, 18, 14, 14].