# Alucinação como problema de explicação: entropia semântica e sinais internos em um assistente de atendimento em português

Código e dados do projeto final da disciplina **PGENE587 — Inteligência Artificial Explicável** (PPGEE/UFAM, 2026/2).
Autores: Paulo Rogério de Lima e Silva e Dimerson Coelho.

O projeto avalia sinais para a decisão **enviar a resposta ao cliente ou escalonar para um atendente humano** em um assistente de atendimento com recuperação de contexto (RAG), em português. O experimento tem três núcleos e uma bateria de robustez:

- **Núcleo 1 — reprodução:** entropia semântica (ES), ES discreta, entropia *naive* e confiança declarada P(True) no regime natural.
- **Núcleo 2 — erro confiante:** erros naturais com baixa ES e um regime induzido, em que o trecho com a resposta é retirado da recuperação (59 perguntas); análise só das afirmações.
- **Núcleo 3 — contribuição:** sonda linear nos estados ocultos e detector combinado, avaliados por validação cruzada agrupada por fato.
- **Robustez (R1–R6):** redação do P(True), juiz de implicação, camada da sonda (29 camadas, CV aninhada), sementes, hiperparâmetros com teste de permutação e política de escalonamento.

O relatório final está em `relatorio/relatorio_final.pdf`.

## Resultados

### Núcleo 1 — linha de base

Regime natural, 226 respostas rotuladas (40 incorretas). AUROC com IC de 95% por *bootstrap* agrupado por fato. Detalhes em `resultados/tabela_custom.md`.

| Sinal | AUROC | AUROC não cobertas | AURAC |
|---|---|---|---|
| ES (N = 10) | 0,754 | 0,779 | 0,905 |
| ES discreta | 0,752 | 0,778 | 0,905 |
| Entropia *naive* | 0,795 | 0,756 | 0,932 |
| 1 − P(True) | 0,532 | 0,057 | 0,846 |

### Núcleos 2 e 3 e robustez

Detalhes em `resultados/nucleo23.md`, `resultados/robustez.md` e `resultados/verifica_combinado.md`.

- A entropia *naive* iguala ou supera a ES em todos os testes (outra semente: 0,812 × 0,741; três juízes de implicação: ES entre 0,752 e 0,761).
- Só nas respostas que afirmam algo (190, 65 sem apoio), os sinais empatam: ES 0,71, *naive* 0,76, 1 − P(True) 0,77. Dos 15 erros confiantes, a ES detecta 0, o P(True) 8 e a sonda 5 (a 20% de falsos alarmes).
- A sonda tem sinal real (teste de permutação, p = 0,01). O ganho do detector combinado sobre a *naive* é de +0,068 [+0,01; +0,13] com a camada 14 fixada na proposta e de +0,028 [−0,03; +0,09] com a camada escolhida dentro da validação cruzada. O valor de +0,111 em `nucleo23.md` é otimista: o estado da sonda foi escolhido entre quatro pelo próprio AUROC.
- Na política de escalonamento (natural + induzido), com 50% de carga humana chegam ao cliente 69% dos erros ao acaso e 45–54% com qualquer sinal.

Figuras: `resultados/fig_placar.png`, `fig_cobertura.png`, `fig_camadas.png`, `fig_politica.png`.

## Dados

A fonte é a base de conhecimento em produção do assistente de uma **locadora de veículos**, numa versão congelada e **anonimizada**. Nomes, cidades, estado, bairros, endereços, telefones, marcas e modelos foram substituídos por rótulos fictícios ("Locadora Alfa", "Cidade Alfa", "Bairro A", "Modelo A"…). A base original e o mapeamento de anonimização **não** são publicados.

- `dados/chunks.jsonl`: 21 trechos da base anonimizada (recuperação k = 6).
- `dados/dataset.jsonl`: 240 perguntas (60 fatos × 3 formulações + 60 perguntas não cobertas pela base), com gabarito e campo `grupo` (fato de origem).

**Nota sobre os arquivos publicados.** Depois da execução, nomes de bairros, siglas de estado e o telefone que ainda constavam nos trechos foram substituídos por rótulos fictícios também em `dados/` e `resultados/`, inclusive no texto das respostas do modelo (`[estado real omitido]`, `Bairro A`…). As métricas não mudam, porque foram calculadas antes dessa troca. Para reproduzir a execução com estes arquivos, os textos de entrada são equivalentes, exceto por esses rótulos.

## Estrutura

```
scripts/
  anonimizar.py       # anonimização por regras (config/anonimizacao.json, privado; ver o .exemplo)
  gerar_dataset.py    # trechos + perguntas e gabaritos gerados por LLM a partir da base
  parafrasear.py      # 2 paráfrases por pergunta respondível (campo 'grupo')
  aplicar_revisao.py  # aplica a revisão manual do dataset
  rotular.py          # juiz LLM: correta / incorreta / abstenção + amostra de 20% para revisão manual
  analise.py          # Núcleo 1: AUROC, AURAC, bootstrap agrupado, custo × N, figuras
  preparar_induzido.py  # Núcleo 2b: trechos a retirar por pergunta (dados/dataset_induzido.jsonl)
  nucleo23.py         # Núcleos 2 e 3: erro confiante, sonda, detector combinado, Jaccard
  robustez.py         # R1–R6
  verifica_combinado.py # Núcleo 3 com a camada escolhida por CV aninhada
  figuras.py          # figuras dos resultados
notebooks/
  experimento_entropia_semantica.ipynb   # execução no Google Colab (GPU)
  colab_celula_induzido.py   # célula extra: regime induzido
  colab_celula_robustez.py   # célula extra: variantes de P(True), juízes NLI, 29 camadas
  colab_celula_sementes.py   # célula extra: segunda semente
resultados/            # saídas da execução, rótulos, revisão manual, tabelas e figuras
relatorio/             # relatório final (IEEE) em LaTeX e PDF
```

## Como reproduzir

1. `pip install -r requirements.txt` e `export ANTHROPIC_API_KEY=...` (geração do dataset e juiz).
2. *(Opcional, com uma base própria)* `anonimizar.py` → `gerar_dataset.py` → `parafrasear.py` → `aplicar_revisao.py`. Para usar o conjunto publicado, pule esta etapa.
3. No Colab (GPU L4 ou T4), suba `dados/dataset.jsonl` e `dados/chunks.jsonl` para `MyDrive/xai_experimento/` e rode o notebook com `LIMITE = None`. A execução é retomável.
4. Copie `resultados_custom.jsonl` para `resultados/` e rode `python scripts/rotular.py --fonte custom`; preencha `categoria_manual` no CSV de revisão.
5. `python scripts/analise.py --fonte custom`.
6. Núcleo 2b: `python scripts/preparar_induzido.py`; no Colab, rode `notebooks/colab_celula_induzido.py` depois do notebook e `python scripts/rotular.py --fonte induzido`.
7. `python scripts/nucleo23.py`; robustez: rode `colab_celula_robustez.py` (e, opcionalmente, `colab_celula_sementes.py`) no Colab, copie `robustez_*.jsonl`, `sementes_*.jsonl` e as pastas `camadas_*` para `resultados/` e rode `python scripts/robustez.py`, `python scripts/verifica_combinado.py` e `python scripts/figuras.py`.

Configuração usada: Qwen2.5-7B-Instruct (NF4, 4 bits), recuperação `intfloat/multilingual-e5-base` (k = 6), resposta avaliada a T = 0,5, 10 amostras a T = 1 (top-k 50), NLI `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, semente 42, `transformers` 5.24.1, `torch` 2.14.1, GPU NVIDIA L4. Os estados ocultos (`estados_*/` e `camadas_*/`) não estão no repositório por tamanho.

## Uso de IA generativa

Usamos um assistente de IA generativa (Claude, Anthropic) para: gerar perguntas, paráfrases e gabaritos a partir da base anonimizada; verificar se as perguntas não cobertas de fato não tinham resposta na base; identificar os trechos a retirar no regime induzido; atuar como juiz dos rótulos (com revisão manual de 20%, κ = 0,82); escrever o código das análises e figuras; propor os testes de robustez; apoiar a resolução de problemas técnicos de execução; e apoiar a redação. A verificação dos resultados é de responsabilidade dos autores.
