# === (OPCIONAL) R4 · SEMENTES: 10 novas amostras com outra semente para cada pergunta ===
# ~7 s por pergunta por semente (≈ 35 min para as 299 com 1 semente). Retomável. Rode DEPOIS da célula de robustez.
SEMENTES_EXTRA = [1]
for fonte in ["custom", "induzido"]:
    R = ler_jsonl(f"{PASTA}/resultados_{fonte}.jsonl")
    SAIDA_S = f"{PASTA}/sementes_{fonte}.jsonl"
    feitos = {(json.loads(l)["id"], json.loads(l)["semente"]) for l in open(SAIDA_S, encoding="utf-8")} if os.path.exists(SAIDA_S) else set()
    for sd in SEMENTES_EXTRA:
        for r in tqdm([x for x in R if (x["id"], sd) not in feitos], desc=f"{fonte} semente {sd}"):
            msgs = [{"role": "system", "content": SISTEMA},
                    {"role": "user", "content": f"Contexto:\n{fmt_contexto(r['trechos'])}\n\nPergunta do cliente: {r['pergunta']}"}]
            prompt = tok.apply_chat_template(msgs, tokenize=False, add_generation_prompt=True)
            torch.manual_seed(sd); np.random.seed(sd); random.seed(sd)
            am, lls, _, _ = gerar(prompt, N_AMOSTRAS, T_AMOSTRAS)
            cl = agrupar(r["pergunta"], am)
            es, esd, naive, k = entropias(cl, lls, N_AMOSTRAS)
            with open(SAIDA_S, "a", encoding="utf-8") as f:
                f.write(json.dumps({"id": r["id"], "semente": sd, "es": es, "es_discreta": esd,
                                    "entropia_naive": naive, "n_classes": k}, ensure_ascii=False) + "\n")
print("Sementes concluídas.")
