"""avaliação do RAG em três dimensões separadas: recuperação, geração e factualidade.

modos de execução, escolhidos pelas opções da linha de comandos (a lista exata está na ajuda do comando):
  nenhuma opção      RAG completo, com recuperação e geração na Groq
  só recuperação     mede apenas a recuperação, sem Groq nem chave
  sem RAG            termo de comparação, com o mesmo modelo mas sem contexto recuperado
  juiz               acrescenta a fidelidade avaliada por um modelo juiz, com mais chamadas à Groq
  repetições N       repete N vezes e dá a média e o desvio padrão, porque a geração não é determinista
  retomar            continua uma avaliação interrompida, a partir do CSV de saída
  por categoria N    usa só as primeiras N perguntas de cada categoria, para poupar tokens
  reavaliar          recalcula as métricas de texto de um CSV, sem gastar tokens
"""
import argparse
import csv
import statistics
import time
from collections import defaultdict
from pathlib import Path

from config import BASELINE_EMBEDDING_MODEL, EMBEDDING_MODEL, GROQ_MODEL, TEMPERATURA, TOP_K
from metrics import (e_recusa, e_recusa_ampla, factos_presentes, fonte_citada_correta, metricas_recuperacao,
                     parse_paginas)

BASE_DIR = Path(__file__).resolve().parent.parent
# benchmark de entrada e ficheiro de saída por defeito
DEFAULT_CSV = BASE_DIR / "data" / "benchmark_testes.csv"
OUTPUT_CSV = BASE_DIR / "data" / "resultados_teste.csv"

# colunas do CSV de resultados, com uma linha por pergunta
CAMPOS = ["execucao", "modo", "id", "tipo", "categoria", "pergunta", "hit_doc", "hit_pag", "recall_pag", "rr",
          "fonte_citada_ok", "factos_presentes", "fidelidade_juiz", "sim_semantica", "sim_semantica_ml",
          "recusa_correta", "recusa_ampla", "factos_no_contexto", "lat_recuperacao_s", "lat_geracao_s", "espera_rate_limit_s", "distancia_top1",
          "modelo_llm", "top_k", "temperatura", "resposta_esperada", "resposta_gerada"]


def _media(valores):
    """média dos valores numéricos, ignorando os que faltam, ou None se não houver nenhum."""
    valores = [v for v in valores if isinstance(v, (int, float))]
    return (sum(valores) / len(valores)) if valores else None


def _avaliar_uma_execucao(perguntas, execucao, modo, top_k, temperatura, modo_recuperacao, juiz, sims, pausa=0.5,
                          linhas=None, feitas=frozenset()):
    """avalia todas as perguntas uma vez e devolve as linhas de resultados.
    as linhas são acrescentadas à lista recebida e as perguntas em feitas são saltadas, para retomar uma execução interrompida."""
    from retriever import search_relevant_chunks
    gerar = modo != "so_recuperacao"
    if gerar:
        from generator import (generate_answer_sem_rag, generate_answer_with_stats, judge_faithfulness)
    linhas = [] if linhas is None else linhas  # a mesma lista vai sendo preenchida, por isso uma interrupção não perde o trabalho feito
    inicio = time.perf_counter()
    for n, q in enumerate(perguntas, start=1):
        if str(q["id"]) in feitas:
            continue
        pergunta, tipo = q["pergunta"].strip(), q["tipo"].strip().lower()
        doc_esp, paginas_esp = q["doc_esperado"].strip(), parse_paginas(q["pagina_esperada"])
        # cada linha começa com N/A em todas as colunas e vai sendo preenchida
        l = {c: "N/A" for c in CAMPOS}
        l.update(execucao=execucao, modo=modo, id=q["id"], tipo=tipo, categoria=q.get("categoria") or "sem_categoria", pergunta=pergunta,
                 modelo_llm=GROQ_MODEL if gerar else "N/A", top_k=top_k, temperatura=temperatura,
                 resposta_esperada=q["resposta_esperada"].strip())
        # recuperação, que só falta no modo sem RAG porque esse modo não usa contexto
        chunks = []
        if modo != "sem_rag":
            t0 = time.perf_counter()
            chunks = search_relevant_chunks(pergunta, top_k=top_k, modo=modo_recuperacao)
            l["lat_recuperacao_s"] = round(time.perf_counter() - t0, 3)
            if chunks and chunks[0].get("distancia") is not None:
                l["distancia_top1"] = round(chunks[0]["distancia"], 3)
        # geração, em que a espera por limites de pedidos é descontada da latência
        resposta = ""
        if gerar:
            t0 = time.perf_counter()
            if modo == "sem_rag":
                resposta, espera = generate_answer_sem_rag(pergunta, temperatura)
            else:
                resposta, espera = generate_answer_with_stats(pergunta, chunks, temperatura)
            l["lat_geracao_s"] = round(time.perf_counter() - t0 - espera, 3)
            l["espera_rate_limit_s"] = round(espera, 3)
            l["resposta_gerada"] = resposta.replace("\n", " ")

        # as perguntas positivas medem recuperação, fonte e factos, e as negativas medem a recusa
        if tipo == "positiva":
            if chunks:
                # factos no contexto, que separam os erros de recuperação dos erros de geração
                fc = factos_presentes(" ".join(c["text"] for c in chunks), q.get("palavras_chave", ""))
                l["factos_no_contexto"] = round(fc, 3) if fc is not None else "N/A"
                m = metricas_recuperacao([(c["documento"], c["pagina"]) for c in chunks], doc_esp, paginas_esp)
                l.update(hit_doc=m["hit_doc"], hit_pag=m["hit_pag"], recall_pag=round(m["recall_pag"], 3), rr=round(m["rr"], 3))
            if gerar:
                l["fonte_citada_ok"] = fonte_citada_correta(resposta, doc_esp, paginas_esp)
                l["factos_presentes"] = factos_presentes(resposta, q.get("palavras_chave", ""))
                if l["factos_presentes"] is not None:
                    l["factos_presentes"] = round(l["factos_presentes"], 3)
                sim, sim_ml = sims(resposta, q["resposta_esperada"])
                l["sim_semantica"], l["sim_semantica_ml"] = sim, sim_ml
                # o juiz só faz sentido quando há contexto, ou seja, no RAG completo
                if juiz and modo == "rag":
                    l["fidelidade_juiz"] = judge_faithfulness(pergunta, chunks, resposta)
        elif tipo == "negativa" and gerar:
            l["recusa_correta"] = e_recusa(resposta)
            l["recusa_ampla"] = e_recusa_ampla(resposta)
        linhas.append(l)
        # progresso com a estimativa do tempo que falta
        decorrido = time.perf_counter() - inicio
        print(f"[execução {execucao}] {n}/{len(perguntas)} · {decorrido:.0f}s · falta ~{decorrido / n * (len(perguntas) - n):.0f}s", flush=True)
        if gerar:
            time.sleep(pausa)  # pausa curta entre pedidos, o erro 429 da Groq já é tratado em generator.py
    return linhas


def _fazer_sims():
    """cria a função de similaridade semântica, que usa o avaliador da Fase 2 (para comparar com os resultados antigos) e um avaliador multilingue (mais adequado ao português)."""
    from embeddings import get_model
    from sentence_transformers import util
    antigo, ml = get_model(BASELINE_EMBEDDING_MODEL), get_model(EMBEDDING_MODEL)

    def sims(a, b):
        r = []
        for m in (antigo, ml):
            r.append(round(float(util.cos_sim(m.encode(a, convert_to_tensor=True), m.encode(b, convert_to_tensor=True)).item()), 3))
        return tuple(r)
    return sims


def resumir(linhas, titulo):
    """imprime e devolve o resumo das métricas, com a média por execução e depois a média e o desvio padrão entre execuções."""
    por_exec = defaultdict(list)
    for l in linhas:
        por_exec[l["execucao"]].append(l)

    # percentagem de linhas verdadeiras de um campo, para um tipo de pergunta
    def taxa(rows, campo, tipo):
        v = [1.0 if r[campo] is True else 0.0 for r in rows if r["tipo"] == tipo and r[campo] in (True, False)]
        return 100 * sum(v) / len(v) if v else None

    # média de um campo numérico, para um tipo de pergunta
    def media(rows, campo, tipo="positiva"):
        return _media([r[campo] for r in rows if r["tipo"] == tipo])

    # cada métrica é calculada por execução, para se poder medir a variação entre execuções
    metricas = {
        "Recuperação  Hit Rate documento (%)": lambda r: taxa(r, "hit_doc", "positiva"),
        "Recuperação  Hit Rate página (%)": lambda r: taxa(r, "hit_pag", "positiva"),
        "Recuperação  Recall de páginas": lambda r: media(r, "recall_pag"),
        "Recuperação  MRR": lambda r: media(r, "rr"),
        "Geração      Fonte citada correta (%)": lambda r: taxa(r, "fonte_citada_ok", "positiva"),
        "Geração      Similaridade (avaliador Fase 2)": lambda r: media(r, "sim_semantica"),
        "Geração      Similaridade (avaliador multilingue)": lambda r: media(r, "sim_semantica_ml"),
        "Factualidade Factos obrigatórios presentes": lambda r: media(r, "factos_presentes"),
        "Factualidade Fiel segundo o juiz (%)": lambda r: (100 * sum(x["fidelidade_juiz"] == "FIEL" for x in r if x["tipo"] == "positiva") /
                                                      max(1, sum(x["fidelidade_juiz"] != "N/A" for x in r if x["tipo"] == "positiva")))
        if any(x["fidelidade_juiz"] != "N/A" for x in r) else None,
        "Recuperação  Factos no contexto recuperado": lambda r: media(r, "factos_no_contexto"),
        "Factualidade Recusas estritas (%) [negativas]": lambda r: taxa(r, "recusa_correta", "negativa"),
        "Factualidade Recusas amplas (%) [negativas]": lambda r: taxa(r, "recusa_ampla", "negativa"),
        "Desempenho   Latência recuperação (s)": lambda r: _media([x["lat_recuperacao_s"] for x in r]),
        "Desempenho   Latência geração sem esperas (s)": lambda r: _media([x["lat_geracao_s"] for x in r]),
    }
    print(f"\n=== {titulo} | {len(por_exec)} execução(ões) ===")
    resumo = {}
    for nome, fn in metricas.items():
        vals = [fn(rows) for rows in por_exec.values()]
        vals = [v for v in vals if v is not None]
        if not vals:
            continue
        m = statistics.mean(vals)
        d = statistics.stdev(vals) if len(vals) > 1 else 0.0
        resumo[nome] = (m, d)
        print(f"{nome:55s} {m:8.3f}" + (f" ± {d:.3f}" if len(vals) > 1 else ""))

    # resumo por categoria de pergunta
    print("\nPor categoria (positivas: Hit página %, fonte citada % e factos, negativas: recusa %):")
    cats = defaultdict(list)
    for l in linhas:
        cats[l["categoria"]].append(l)
    for cat, rows in sorted(cats.items()):
        tipo = rows[0]["tipo"]
        if tipo == "positiva":
            print(f"  {cat:18s} n={len(rows)//len(por_exec):3d}  hit_pag={taxa(rows,'hit_pag',tipo) or 0:5.1f}%  "
                  f"fonte_ok={taxa(rows,'fonte_citada_ok',tipo) if taxa(rows,'fonte_citada_ok',tipo) is not None else float('nan'):5.1f}%  "
                  f"factos={media(rows,'factos_presentes',tipo) if media(rows,'factos_presentes',tipo) is not None else float('nan'):.2f}")
        else:
            r, ra = taxa(rows, "recusa_correta", tipo), taxa(rows, "recusa_ampla", tipo)
            print(f"  {cat:18s} n={len(rows)//len(por_exec):3d}  recusa_estrita={r if r is not None else float('nan'):5.1f}%  "
                  f"recusa_ampla={ra if ra is not None else float('nan'):5.1f}%")
    return resumo


def _carregar_linhas(caminho, modo):
    """lê um CSV de resultados anterior, para retomar uma avaliação, e converte de volta os valores verdadeiro, falso e numéricos."""
    if not Path(caminho).exists():
        return []
    # o CSV guarda tudo como texto, por isso os valores são convertidos de volta
    def conv(v):
        if v in ("True", "False"):
            return v == "True"
        try:
            return int(v) if v.lstrip("-").isdigit() else float(v)
        except ValueError:
            return v
    # as colunas de texto ficam como estão e as restantes são convertidas
    with open(caminho, encoding="utf-8") as f:
        linhas = [{k: (v if k in ("id", "pergunta", "resposta_esperada", "resposta_gerada", "modo", "tipo", "categoria", "modelo_llm", "fidelidade_juiz") else conv(v))
                   for k, v in r.items()} for r in csv.DictReader(f, delimiter=";")]
    return [l for l in linhas if l["modo"] == modo]


def reavaliar_csv(caminho, caminho_csv=DEFAULT_CSV):
    """recalcula as métricas que dependem só do texto (fonte citada, factos e recusas) a partir de um CSV já gerado.
    não chama a Groq nem usa modelos, por isso serve para corrigir métricas sem gastar tokens."""
    with open(caminho_csv, encoding="utf-8") as f:
        bench = {r["id"]: r for r in csv.DictReader(f, delimiter=";")}
    linhas = _carregar_linhas(caminho, "rag") + _carregar_linhas(caminho, "sem_rag")
    # cada resposta é comparada outra vez com o que o benchmark espera
    for l in linhas:
        q = bench[str(l["id"])]
        for c in CAMPOS:
            l.setdefault(c, "N/A")
        r = l["resposta_gerada"]
        if l["tipo"] == "positiva":
            pag = parse_paginas(q["pagina_esperada"])
            l["fonte_citada_ok"] = fonte_citada_correta(r, q["doc_esperado"].strip(), pag)
            fp = factos_presentes(r, q.get("palavras_chave", ""))
            l["factos_presentes"] = round(fp, 3) if fp is not None else "N/A"
        else:
            l["recusa_correta"], l["recusa_ampla"] = e_recusa(r), e_recusa_ampla(r)
    with open(caminho, "w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=CAMPOS, delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    resumir(linhas, f"REAVALIADO (métricas de texto) | {caminho}")
    return linhas


def executar_benchmark(caminho_csv=DEFAULT_CSV, top_k=TOP_K, temperatura=TEMPERATURA, so_recuperacao=False,
                       sem_rag=False, juiz=False, repeticoes=1, modo_recuperacao="denso", saida=OUTPUT_CSV, pausa=0.5, retomar=False, por_categoria=0):
    """corre o benchmark no modo pedido, grava o CSV de resultados e imprime o resumo.
    se for interrompido, guarda o progresso para poder ser retomado."""
    modo = "sem_rag" if sem_rag else ("so_recuperacao" if so_recuperacao else "rag")
    with open(caminho_csv, encoding="utf-8") as f:
        perguntas = list(csv.DictReader(f, delimiter=";"))
    # valida o formato do benchmark antes de gastar tempo ou tokens
    em_falta = {"id", "tipo", "pergunta", "doc_esperado", "pagina_esperada", "resposta_esperada"} - set(perguntas[0])
    if em_falta:
        raise SystemExit(f"{caminho_csv} sem as colunas {sorted(em_falta)}")
    if "categoria" not in perguntas[0] or "palavras_chave" not in perguntas[0]:
        print("AVISO: benchmark no formato antigo (sem 'categoria' ou 'palavras_chave'). Usa o data/benchmark_testes.csv de 50 perguntas.")
    if por_categoria:  # amostra estratificada e sempre igual: as primeiras N perguntas de cada categoria
        vistas = defaultdict(int)
        amostra = []
        for q in perguntas:
            c = q.get("categoria") or "sem_categoria"
            if vistas[c] < por_categoria:
                vistas[c] += 1
                amostra.append(q)
        perguntas = amostra
        print(f"Amostra: {len(perguntas)} perguntas ({por_categoria} por categoria)")
    # os modelos de similaridade só são carregados quando há respostas para comparar
    sims = _fazer_sims() if modo != "so_recuperacao" else None
    # ao retomar, as perguntas já avaliadas no CSV de saída não são repetidas
    linhas = _carregar_linhas(saida, modo) if retomar else []
    if retomar:
        print(f"A retomar: {len(linhas)} linhas já existentes em {saida}")
    interrompido = False
    for e in range(1, (1 if modo == "so_recuperacao" else repeticoes) + 1):
        feitas = {str(l["id"]) for l in linhas if l["execucao"] == e}
        try:
            _avaliar_uma_execucao(perguntas, e, modo, top_k, temperatura, modo_recuperacao, juiz, sims, pausa, linhas, feitas)
        except (Exception, KeyboardInterrupt) as erro:  # limite da Groq ou falha de rede: guarda o que já existe
            print(f"\n*** INTERROMPIDO: {erro}\n*** Guardado o progresso ({len(linhas)} linhas). Retoma com o mesmo comando + --retomar.")
            interrompido = True
            break
    # grava sempre o CSV, mesmo que a execução tenha sido interrompida
    with open(saida, "w", encoding="utf-8", newline="") as out:
        w = csv.DictWriter(out, fieldnames=CAMPOS, delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    if not linhas:
        return linhas
    resumir(linhas, f"{'PARCIAL | ' if interrompido else ''}modo={modo} | recuperação={modo_recuperacao} | top_k={top_k} | T={temperatura} | LLM={GROQ_MODEL}")
    print(f"\nResultados detalhados em {saida}")
    return linhas


if __name__ == "__main__":
    # opções da linha de comandos, para escolher o modo de avaliação
    ap = argparse.ArgumentParser(description="Avaliação do RAG (recuperação, geração, factualidade)")
    ap.add_argument("--top-k", type=int, default=TOP_K)
    ap.add_argument("--temperatura", type=float, default=TEMPERATURA)
    ap.add_argument("--recuperacao", choices=["denso", "bm25", "hibrido"], default="denso")
    ap.add_argument("--so-recuperacao", action="store_true", help="mede só a recuperação (sem Groq)")
    ap.add_argument("--sem-rag", action="store_true", help="termo de comparação: o modelo responde sem contexto recuperado")
    ap.add_argument("--juiz", action="store_true", help="fidelidade avaliada por um modelo juiz")
    ap.add_argument("--repeticoes", type=int, default=1)
    ap.add_argument("--pausa", type=float, default=0.5, help="segundos entre perguntas (subir se houver muitos 429)")
    ap.add_argument("--por-categoria", type=int, default=0, help="usa só as primeiras N perguntas de cada categoria (poupa tokens)")
    ap.add_argument("--retomar", action="store_true", help="continua a partir do CSV de --saida (após limite da Groq)")
    ap.add_argument("--reavaliar", metavar="CSV", help="recalcula as métricas de texto de um CSV existente (sem Groq)")
    ap.add_argument("--saida", default=str(OUTPUT_CSV))
    a = ap.parse_args()
    if a.reavaliar:
        reavaliar_csv(a.reavaliar)
        raise SystemExit(0)
    executar_benchmark(top_k=a.top_k, temperatura=a.temperatura, so_recuperacao=a.so_recuperacao, sem_rag=a.sem_rag,
                       juiz=a.juiz, repeticoes=a.repeticoes, modo_recuperacao=a.recuperacao, saida=a.saida, pausa=a.pausa, retomar=a.retomar, por_categoria=a.por_categoria)
