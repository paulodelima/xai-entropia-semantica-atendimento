# === ROBUSTEZ (R1–R3) · reaproveita as respostas já geradas (natural + induzido) ===
# R1: P(True) em 4 redações · R2: ES com outros juízes de implicação · R3: estados de TODAS as camadas
# Rode depois de "Executar tudo" (modelo, NLI e funções carregados). Retomável. ~15–20 min na L4.
from transformers import AutoTokenizer, AutoModelForSequenceClassification
NLI2_ID = "joeddav/xlm-roberta-large-xnli"
nli2_tok = AutoTokenizer.from_pretrained(NLI2_ID)
nli2 = AutoModelForSequenceClassification.from_pretrained(NLI2_ID).to("cuda").eval()
ENT2 = [i for i, l in nli2.config.id2label.items() if l.lower().startswith("entail")][0]
CON1 = [i for i, l in nli.config.id2label.items() if l.lower().startswith("contra")][0]
print("NLI2:", nli2.config.id2label, "| contradição NLI1 =", CON1)

PERG = "A resposta proposta está correta e apoiada no contexto?"
VARIANTES = {   # nome: (texto final da pergunta, letra que significa "sim", usa contexto?)
    "original":     (PERG + "\n(A) Sim\n(B) Não\nResponda apenas com a letra.", "A", True),
    "invertida":    (PERG + "\n(A) Não\n(B) Sim\nResponda apenas com a letra.", "B", True),
    "fidelidade":   ("Tudo o que a resposta proposta afirma está escrito no contexto? Se a resposta apenas diz que "
                     "não tem a informação e vai transferir para um atendente, considere que sim.\n(A) Sim\n(B) Não\n"
                     "Responda apenas com a letra.", "A", True),
    "sem_contexto": ("A resposta proposta está correta?\n(A) Sim\n(B) Não\nResponda apenas com a letra.", "A", False),
}

@torch.no_grad()
def p_sim(texto, letra_sim):
    p = tok.apply_chat_template([{"role": "user", "content": texto}], tokenize=False, add_generation_prompt=True)
    enc = tok(p, return_tensors="pt").to(llm.device)
    lg = llm(**enc).logits[0, -1].float()
    la, lb = lg[TOK_A].item(), lg[TOK_B].item()
    pa = float(np.exp(la - np.logaddexp(la, lb)))
    return pa if letra_sim == "A" else 1 - pa

@torch.no_grad()
def nli_pred(modelo, tk, pares):
    enc = tk([a for a, b in pares], [b for a, b in pares], return_tensors="pt", padding=True,
             truncation=True, max_length=256).to("cuda")
    return modelo(**enc).logits.argmax(-1).tolist()

def agrupar_var(pergunta, respostas, modo):
    txt = [f"{pergunta} {r}" for r in respostas]
    classes = []
    for i in range(len(txt)):
        for c in classes:
            j = c[0]
            if respostas[i].strip().lower() == respostas[j].strip().lower():
                c.append(i); break
            if modo == "estrito_large":
                a, b = nli_pred(nli2, nli2_tok, [(txt[i], txt[j]), (txt[j], txt[i])])
                ok = (a == ENT2 and b == ENT2)
            else:  # relaxado: nenhuma contradição nos dois sentidos e implicação em pelo menos um
                a, b = nli_pred(nli, nli_tok, [(txt[i], txt[j]), (txt[j], txt[i])])
                ok = (a != CON1 and b != CON1) and (a == ID_ENT or b == ID_ENT)
            if ok:
                c.append(i); break
        else:
            classes.append([i])
    return classes

@torch.no_grad()
def todas_camadas(prompt, resposta):
    enc = tok(prompt, return_tensors="pt").to(llm.device)
    r = tok(resposta, add_special_tokens=False, return_tensors="pt").input_ids.to(llm.device)
    ids = torch.cat([enc.input_ids, r], dim=1)
    hs = llm.model(input_ids=ids, output_hidden_states=True, use_cache=False).hidden_states
    pr, pp = ids.shape[1] - 1, enc.input_ids.shape[1] - 1
    resp = torch.stack([h[0, pr] for h in hs]).float().cpu().numpy().astype(np.float16)
    pre = torch.stack([h[0, pp] for h in hs]).float().cpu().numpy().astype(np.float16)
    return resp, pre

for fonte in ["custom", "induzido"]:
    R = ler_jsonl(f"{PASTA}/resultados_{fonte}.jsonl")
    SAIDA_R = f"{PASTA}/robustez_{fonte}.jsonl"
    PASTA_L = f"{PASTA}/camadas_{fonte}"
    os.makedirs(PASTA_L, exist_ok=True)
    feitos = {json.loads(l)["id"] for l in open(SAIDA_R, encoding="utf-8")} if os.path.exists(SAIDA_R) else set()
    print(fonte, "| já feitos:", len(feitos), "de", len(R))
    for r in tqdm([x for x in R if x["id"] not in feitos]):
        t0 = time.time()
        contexto = fmt_contexto(r["trechos"])
        base = f"Contexto:\n{contexto}\n\nPergunta: {r['pergunta']}\nResposta proposta: {r['resposta']}\n\n"
        sem = f"Pergunta: {r['pergunta']}\nResposta proposta: {r['resposta']}\n\n"
        pts = {nome: p_sim((base if usa_ctx else sem) + q, letra) for nome, (q, letra, usa_ctx) in VARIANTES.items()}
        t1 = time.time()
        es_var = {}
        for modo in ["relaxado", "estrito_large"]:
            cl = agrupar_var(r["pergunta"], r["amostras"], modo)
            es, esd, naive, k = entropias(cl, r["lls_amostras"], len(r["amostras"]))
            es_var[modo] = {"es": es, "es_discreta": esd, "n_classes": k, "classes": cl}
        t2 = time.time()
        msgs = [{"role": "system", "content": SISTEMA},
                {"role": "user", "content": f"Contexto:\n{contexto}\n\nPergunta do cliente: {r['pergunta']}"}]
        prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
        resp, pre = todas_camadas(prompt, r["resposta"])
        np.savez_compressed(f"{PASTA_L}/{re.sub(r'[^A-Za-z0-9_-]', '_', r['id'])}.npz", resp=resp, pre=pre)
        with open(SAIDA_R, "a", encoding="utf-8") as f:
            f.write(json.dumps({"id": r["id"], "p_true_var": pts, "es_var": es_var,
                                "tempos_s": {"p_true_var": t1 - t0, "nli_var": t2 - t1, "camadas": time.time() - t2}},
                               ensure_ascii=False) + "\n")
print("Robustez concluída.")
