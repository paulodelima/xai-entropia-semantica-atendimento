# Alucinação como problema de explicação: entropia semântica e sinais internos em um assistente de atendimento em português

Código e dados do projeto final da disciplina **PGENE587 — Inteligência Artificial Explicável** (PPGEE/UFAM, 2026/2).
Autores: Paulo Rogério de Lima e Silva e Dimerson Coelho.

O projeto avalia sinais para a decisão **enviar a resposta ao cliente ou escalonar para um atendente humano** em um assistente de atendimento com recuperação de contexto (RAG), em português. Esta versão contém o **Núcleo 1 (linha de base)**: entropia semântica (ES), ES discreta, entropia *naive* e confiança declarada P(True), além dos estados ocultos salvos para a sonda linear (Núcleo 3).

## Resultados da linha de base

Regime natural, 226 respostas rotuladas (40 incorretas). AUROC com IC de 95% por *bootstrap* agrupado por fato. Detalhes em `resultados/tabela_custom.md`.

| Sinal | AUROC | AUROC não cobertas | AURAC |
|---|---|---|---|
| ES (N = 10) | 0,754 | 0,779 | 0,905 |
| ES discreta | 0,752 | 0,778 | 0,905 |
| Entropia *naive* | 0,795 | 0,756 | 0,932 |
| 1 − P(True) | 0,532 | 0,057 | 0,846 |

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
  analise.py          # AUROC, AURAC, bootstrap agrupado, custo × N, figuras
notebooks/
  experimento_entropia_semantica.ipynb   # execução no Google Colab (GPU)
resultados/            # saídas da execução, rótulos, revisão manual, tabelas e figuras
```

## Como reproduzir

1. `pip install -r requirements.txt` e `export ANTHROPIC_API_KEY=...` (geração do dataset e juiz).
2. *(Opcional, com uma base própria)* `anonimizar.py` → `gerar_dataset.py` → `parafrasear.py` → `aplicar_revisao.py`. Para usar o conjunto publicado, pule esta etapa.
3. No Colab (GPU L4 ou T4), suba `dados/dataset.jsonl` e `dados/chunks.jsonl` para `MyDrive/xai_experimento/` e rode o notebook com `LIMITE = None`. A execução é retomável.
4. Copie `resultados_custom.jsonl` para `resultados/` e rode `python scripts/rotular.py --fonte custom`; preencha `categoria_manual` no CSV de revisão.
5. `python scripts/analise.py --fonte custom`.

Configuração usada: Qwen2.5-7B-Instruct (NF4, 4 bits), recuperação `intfloat/multilingual-e5-base` (k = 6), resposta avaliada a T = 0,5, 10 amostras a T = 1 (top-k 50), NLI `MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7`, semente 42, `transformers` 5.24.1, `torch` 2.14.1, GPU NVIDIA L4. Os estados ocultos (`estados_custom/`) não estão no repositório por tamanho.

## Uso de IA generativa

Usamos um assistente de IA generativa (Claude, Anthropic) para: gerar perguntas, paráfrases e gabaritos a partir da base anonimizada; verificar se as perguntas não cobertas de fato não tinham resposta na base; atuar como juiz dos rótulos (com revisão manual de 20%, κ = 0,82); escrever o código; apoiar a resolução de problemas técnicos de execução; e apoiar a redação. A verificação dos resultados é de responsabilidade dos autores.
