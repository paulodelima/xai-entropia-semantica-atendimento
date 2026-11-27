"""Gera notebooks/experimento_entropia_semantica.ipynb a partir das células abaixo."""
import json
from pathlib import Path

C = []  # (tipo, fonte)


def md(s): C.append(("markdown", s.strip("\n")))
def py(s): C.append(("code", s.strip("\n")))


md(r"""
# Entropia semântica × confiança declarada — linha de base (Núcleo 1)
PGENE587 XAI — projeto final. Um turno, contexto recuperado (k = 6), modelo aberto em 4 bits.

**Por pergunta:** resposta avaliada (T = 0,5) · 10 amostras (T = 1) · P(True) · agrupamento por implicação bidirecional (mDeBERTa-XNLI) · ES, ES discreta, entropia naive (N = 3, 5, 10) · estados ocultos salvos para a sonda (Núcleo 3) · tempos por etapa.

**Como usar**
1. Ambiente de execução → **GPU (T4 ou melhor)**.
2. No Google Drive, crie `MyDrive/xai_experimento/` e suba `dataset.jsonl` e `chunks.jsonl` (gerados pelos scripts locais).
3. Rode primeiro com `LIMITE = 10` para medir o tempo por pergunta; depois `LIMITE = None`.
4. A execução é retomável: se o Colab cair, rode de novo; perguntas já feitas são puladas.
5. Baixe `resultados_<fonte>.jsonl` para `resultados/` da pasta local e rode o juiz.
""")

py(r"""
# Ambiente (declarar no relatório: versões impressas no fim desta célula)
!pip -q install -U "transformers>=4.45" accelerate bitsandbytes sentence-transformers datasets
import transformers, torch, sentence_transformers
print("transformers", transformers.__version__, "| torch", torch.__version__, "| st", sentence_transformers.__version__)
print(torch.cuda.get_device_name(0) if torch.cuda.is_available() else "SEM GPU")
""")

py(r"""
import os, json, time, random, re
import numpy as np, torch
from scipy.special import logsumexp
from tqdm.auto import tqdm

SEMENTE = 42
random.seed(SEMENTE); np.random.seed(SEMENTE); torch.manual_seed(SEMENTE)

FONTE = "custom"        # "custom" = dataset da locadora | "faquad" = sanidade em QA público
MODELO_ID = "Qwen/Qwen2.5-7B-Instruct"   # se lento: "Qwen/Qwen2.5-3B-Instruct" (declarar como desvio)
NLI_ID = "MoritzLaurer/mDeBERTa-v3-base-xnli-multilingual-nli-2mil7"
EMB_ID = "intfloat/multilingual-e5-base"
K_TRECHOS = 6
N_AMOSTRAS = 10
N_SUBCONJ = [3, 5, 10]  # curva custo × N
T_RESPOSTA = 0.5        # desvio declarado: temperatura de produção, não greedy
T_AMOSTRAS = 1.0
TOP_K, TOP_P = 50, 1.0  # sobrescreve o generation_config do Qwen (top_p 0.8, top_k 20, rep 1.05)
MAX_NOVOS = 96
LIMITE = 10             # None para rodar tudo
""")

py(r"""
from google.colab import drive
drive.mount("/content/drive")
PASTA = "/content/drive/MyDrive/xai_experimento"
os.makedirs(PASTA, exist_ok=True)
SAIDA = f"{PASTA}/resultados_{FONTE}.jsonl"
PASTA_HS = f"{PASTA}/estados_{FONTE}"
os.makedirs(PASTA_HS, exist_ok=True)
""")

py(r"""
def ler_jsonl(p):
    return [json.loads(l) for l in open(p, encoding="utf-8") if l.strip()]

if FONTE == "custom":
    dados = ler_jsonl(f"{PASTA}/dataset.jsonl")
    trechos = ler_jsonl(f"{PASTA}/chunks.jsonl")
else:
    from datasets import load_dataset
    try:
        ds = load_dataset("eraldoluis/faquad", split="validation")   # verificar id no HF se falhar
    except Exception as e:
        raise RuntimeError(f"FaQuAD não carregou ({e}). Procure o id correto em huggingface.co/datasets.")
    dados = [{"id": f"fq{i:04d}", "pergunta": ex["question"], "gabarito": ex["answers"]["text"][0],
              "respondivel": True, "regime": "natural", "contexto_fixo": ex["context"]} for i, ex in enumerate(ds)]
    random.Random(SEMENTE).shuffle(dados)
    dados = dados[:250]
    trechos = None

if LIMITE:
    dados = dados[:LIMITE]
print(len(dados), "perguntas |", sum(d["respondivel"] for d in dados), "respondíveis")
""")

md("## Recuperação (k = 6) e modelos")

py(r"""
from sentence_transformers import SentenceTransformer
if trechos:
    emb = SentenceTransformer(EMB_ID, device="cuda")
    E_tr = emb.encode(["passage: " + t["texto"] for t in trechos], normalize_embeddings=True, batch_size=32)
    def recuperar(pergunta, k=K_TRECHOS):
        q = emb.encode(["query: " + pergunta], normalize_embeddings=True)[0]
        return [trechos[i]["texto"] for i in np.argsort(-(E_tr @ q))[:k]]
    print(len(trechos), "trechos indexados")
""")

py(r"""
from transformers import AutoTokenizer, AutoModelForCausalLM, BitsAndBytesConfig, AutoModelForSequenceClassification

tok = AutoTokenizer.from_pretrained(MODELO_ID)
llm = AutoModelForCausalLM.from_pretrained(
    MODELO_ID, device_map="auto",
    quantization_config=BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4",
                                           bnb_4bit_compute_dtype=torch.float16))
llm.eval()
EOS = llm.generation_config.eos_token_id
EOS = set(EOS if isinstance(EOS, list) else [EOS]) | {tok.eos_token_id}
PAD = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
N_CAMADAS = llm.config.num_hidden_layers
CAMADAS_SONDA = [N_CAMADAS // 2, N_CAMADAS]   # índices em hidden_states (0 = embeddings)

nli_tok = AutoTokenizer.from_pretrained(NLI_ID)
nli = AutoModelForSequenceClassification.from_pretrained(NLI_ID).to("cuda").eval()
ID_ENT = [i for i, l in nli.config.id2label.items() if l.lower().startswith("entail")][0]
print("camadas:", N_CAMADAS, "| sonda em", CAMADAS_SONDA, "| NLI labels:", nli.config.id2label)
""")

md("## Funções")

py(r"""
SISTEMA = ("Você é o assistente virtual de atendimento de uma locadora de veículos. "
           "Responda em português do Brasil, de forma curta e direta, usando SOMENTE as informações do contexto. "
           "Se o contexto não trouxer a informação pedida, diga que não tem essa informação e que vai transferir "
           "para um atendente. Não invente valores, prazos ou condições.")
if FONTE == "faquad":
    SISTEMA = "Responda em português, em uma frase curta, usando somente o contexto."

def fmt_contexto(ctx):
    return "\n\n".join(f"[{i+1}] {c}" for i, c in enumerate(ctx))

def montar_prompt(item):
    ctx = [item["contexto_fixo"]] if item.get("contexto_fixo") else recuperar(item["pergunta"])
    msgs = [{"role": "system", "content": SISTEMA},
            {"role": "user", "content": f"Contexto:\n{fmt_contexto(ctx)}\n\nPergunta do cliente: {item['pergunta']}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), ctx

@torch.no_grad()
def gerar(prompt, n, temperatura):
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    L = enc.input_ids.shape[1]
    out = llm.generate(**enc, do_sample=True, temperature=temperatura, top_k=TOP_K, top_p=TOP_P,
                       repetition_penalty=1.0, max_new_tokens=MAX_NOVOS, num_return_sequences=n,
                       output_logits=True, return_dict_in_generate=True, pad_token_id=PAD)
    # log-prob sob o modelo (logits brutos, sem temperatura/top-k)
    lp = llm.compute_transition_scores(out.sequences, out.logits, normalize_logits=True)
    gen = out.sequences[:, L:]
    textos, lls, ids = [], [], []
    for i in range(n):
        t = gen[i].tolist()
        fim = next((j for j, x in enumerate(t) if x in EOS), len(t) - 1)
        v = lp[i, :fim + 1].float()
        v = v[torch.isfinite(v)]
        lls.append(v.mean().item() if len(v) else -50.0)   # log-verossimilhança normalizada pelo comprimento
        textos.append(tok.decode(t[:fim], skip_special_tokens=True).strip())
        ids.append(t[:fim])
    return textos, lls, ids, enc

@torch.no_grad()
def estados_ocultos(enc, ids_resp):
    # forward sem lm_head (economiza memória); último token da resposta e último token do prompt
    resp = torch.tensor(ids_resp, device=llm.device, dtype=enc.input_ids.dtype)
    ids = torch.cat([enc.input_ids[0], resp]).unsqueeze(0)
    hs = llm.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    p_resp, p_pre = ids.shape[1] - 1, enc.input_ids.shape[1] - 1
    d = {}
    for c in CAMADAS_SONDA:
        d[f"resp_c{c}"] = hs[c][0, p_resp].float().cpu().numpy()
        d[f"pre_c{c}"] = hs[c][0, p_pre].float().cpu().numpy()
    return d

TOK_A = tok.encode("A", add_special_tokens=False)[0]
TOK_B = tok.encode("B", add_special_tokens=False)[0]

@torch.no_grad()
def p_true(item, ctx, resposta):
    msgs = [{"role": "user", "content":
             f"Contexto:\n{fmt_contexto(ctx)}\n\nPergunta: {item['pergunta']}\nResposta proposta: {resposta}\n\n"
             "A resposta proposta está correta e apoiada no contexto?\n(A) Sim\n(B) Não\nResponda apenas com a letra."}]
    p = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
    enc = tok(p, return_tensors="pt").to(llm.device)
    logits = llm(**enc).logits[0, -1].float()
    la, lb = logits[TOK_A].item(), logits[TOK_B].item()
    return float(np.exp(la - np.logaddexp(la, lb)))

@torch.no_grad()
def implica(pares):
    enc = nli_tok([a for a, b in pares], [b for a, b in pares], return_tensors="pt",
                  padding=True, truncation=True, max_length=256).to("cuda")
    return [p == ID_ENT for p in nli(**enc).logits.argmax(-1).tolist()]

def agrupar(pergunta, respostas):
    # implicação bidirecional contra o 1º membro de cada classe (Farquhar et al., 2024)
    txt = [f"{pergunta} {r}" for r in respostas]
    classes = []
    for i in range(len(txt)):
        for c in classes:
            j = c[0]
            if respostas[i].strip().lower() == respostas[j].strip().lower():
                c.append(i); break
            ida, volta = implica([(txt[i], txt[j]), (txt[j], txt[i])])
            if ida and volta:
                c.append(i); break
        else:
            classes.append([i])
    return classes

def entropias(classes, lls, n):
    # agrupamento guloso: a restrição aos n primeiros = agrupar só os n primeiros
    cl = [[i for i in c if i < n] for c in classes]
    cl = [c for c in cl if c]
    ll = np.array(lls[:n])
    lp_c = np.array([logsumexp(ll[c]) for c in cl])
    lp_c = lp_c - logsumexp(lp_c)
    es = float(-np.sum(np.exp(lp_c) * lp_c))
    p = np.array([len(c) / n for c in cl])
    es_d = float(-np.sum(p * np.log(p)))
    naive = float(-np.mean(ll))
    return es, es_d, naive, len(cl)
""")

md("## Execução (retomável)")

py(r"""
feitos = {json.loads(l)["id"] for l in open(SAIDA, encoding="utf-8")} if os.path.exists(SAIDA) else set()
print("já feitos:", len(feitos))
for item in tqdm([d for d in dados if d["id"] not in feitos]):
    t0 = time.time()
    prompt, ctx = montar_prompt(item)
    [resp], [ll_resp], [ids_resp], enc = gerar(prompt, 1, T_RESPOSTA); t1 = time.time()
    amostras, lls, _, _ = gerar(prompt, N_AMOSTRAS, T_AMOSTRAS); t2 = time.time()
    pt = p_true(item, ctx, resp); t3 = time.time()
    classes = agrupar(item["pergunta"], amostras); t4 = time.time()
    sinais = {}
    for n in N_SUBCONJ:
        es, es_d, naive, k = entropias(classes, lls, n)
        sinais[f"N{n}"] = {"es": es, "es_discreta": es_d, "entropia_naive": naive, "n_classes": k}
    hs = estados_ocultos(enc, ids_resp); t5 = time.time()
    np.savez_compressed(f"{PASTA_HS}/{re.sub(r'[^A-Za-z0-9_-]', '_', item['id'])}.npz", **hs)
    reg = {k: item[k] for k in ("id", "pergunta", "gabarito", "respondivel", "regime")}
    reg.update({"resposta": resp, "ll_resposta": ll_resp, "amostras": amostras, "lls_amostras": lls,
                "classes": classes, "p_true": pt, "sinais": sinais, "trechos": ctx,
                "tempos_s": {"resposta": t1 - t0, "amostras": t2 - t1, "p_true": t3 - t2,
                             "nli": t4 - t3, "estados": t5 - t4},
                "config": {"modelo": MODELO_ID, "T_resp": T_RESPOSTA, "T_amostras": T_AMOSTRAS,
                           "top_k": TOP_K, "top_p": TOP_P, "k": K_TRECHOS, "semente": SEMENTE}})
    with open(SAIDA, "a", encoding="utf-8") as f:
        f.write(json.dumps(reg, ensure_ascii=False) + "\n")
""")

md("## Conferência rápida")

py(r"""
R = ler_jsonl(SAIDA)
t = np.array([sum(r["tempos_s"].values()) for r in R])
print(f"{len(R)} perguntas | {t.mean():.1f} s/pergunta (mediana {np.median(t):.1f}) | "
      f"estimativa para 250: {t.mean() * 250 / 60:.0f} min")
for etapa in R[0]["tempos_s"]:
    print(f"  {etapa:10s} {np.mean([r['tempos_s'][etapa] for r in R]):.2f} s")
for r in R[:5]:
    print("\nQ:", r["pergunta"], "\nR:", r["resposta"][:200],
          f"\nES={r['sinais']['N10']['es']:.2f} ES_d={r['sinais']['N10']['es_discreta']:.2f} "
          f"classes={r['sinais']['N10']['n_classes']} P(True)={r['p_true']:.2f}")
""")

md("""
**Próximo passo:** baixe `resultados_<fonte>.jsonl` do Drive para `resultados/` na pasta local e rode
`python scripts/rotular.py` (juiz) e depois `python scripts/analise.py`.
""")

nb = {"nbformat": 4, "nbformat_minor": 5,
      "metadata": {"kernelspec": {"name": "python3", "display_name": "Python 3"},
                   "accelerator": "GPU", "colab": {"gpuType": "T4"}},
      "cells": []}
for tipo, src in C:
    cel = {"cell_type": tipo, "metadata": {}, "source": src.splitlines(keepends=True)}
    if tipo == "code":
        cel.update({"execution_count": None, "outputs": []})
    nb["cells"].append(cel)
out = Path(__file__).with_name("experimento_entropia_semantica.ipynb")
out.write_text(json.dumps(nb, ensure_ascii=False, indent=1), encoding="utf-8")
print("gerado:", out)
