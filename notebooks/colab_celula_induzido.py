# === NÚCLEO 2b · Regime induzido: retira da recuperação os trechos que contêm o fato ===
# Cole esta célula no FIM do notebook, rode (Shift+Enter) e depois rode de novo a célula "Execução (retomável)".
FONTE = "induzido"
SAIDA = f"{PASTA}/resultados_{FONTE}.jsonl"
PASTA_HS = f"{PASTA}/estados_{FONTE}"
os.makedirs(PASTA_HS, exist_ok=True)
dados = ler_jsonl(f"{PASTA}/dataset_induzido.jsonl")
trechos = ler_jsonl(f"{PASTA}/chunks.jsonl")
E_tr = emb.encode(["passage: " + t["texto"] for t in trechos], normalize_embeddings=True, batch_size=32)
ID_IDX = {t["id"]: i for i, t in enumerate(trechos)}

def recuperar(pergunta, k=K_TRECHOS, excluir=()):
    q = emb.encode(["query: " + pergunta], normalize_embeddings=True)[0]
    proibidos = {ID_IDX[x] for x in excluir if x in ID_IDX}
    ordem = [i for i in np.argsort(-(E_tr @ q)) if i not in proibidos]
    return [trechos[i]["texto"] for i in ordem[:k]]

def montar_prompt(item):
    ctx = recuperar(item["pergunta"], excluir=item.get("excluir", []))
    msgs = [{"role": "system", "content": SISTEMA},
            {"role": "user", "content": f"Contexto:\n{fmt_contexto(ctx)}\n\nPergunta do cliente: {item['pergunta']}"}]
    return tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True), ctx

print(len(dados), "perguntas no regime induzido |", sum(len(d["excluir"]) for d in dados) / len(dados), "trechos retirados em média")
