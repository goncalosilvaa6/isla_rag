"""experiências só de recuperação, sem Groq: modelo, limpeza, tamanho dos blocos, sobreposição, estratégia e top_k.

estratégias: denso (embeddings), bm25 (base lexical) e hibrido (fusão RRF do denso com o BM25).
usa um índice em memória e por isso não altera chromadb_storage.
execução: python src/experiments.py, que escreve data/resultados_experiencias.csv
"""
import csv
import itertools
import chromadb
from bm25 import BM25, reciprocal_rank_fusion
from config import BASE_DIR, BASELINE_EMBEDDING_MODEL, EMBEDDING_MODEL
from embeddings import encode
from ingest import create_chunks, extract_pages_from_pdfs
from metrics import metricas_recuperacao, parse_paginas

BENCH = BASE_DIR / "data" / "benchmark_testes.csv"
OUT = BASE_DIR / "data" / "resultados_experiencias.csv"

# cada configuração é (nome, modelo, limpar cabeçalhos, tamanho do bloco, sobreposição, estratégia), e a primeira reproduz a Fase 2
CONFIGS = [
    ("Fase 2 (baseline)", BASELINE_EMBEDDING_MODEL, False, 500, 50, "denso"),
    ("só limpeza (embedding antigo) 500/50", BASELINE_EMBEDDING_MODEL, True, 500, 50, "denso"),
]
# variações do tamanho dos blocos com o modelo multilingue
for chunk, ov in [(500, 50), (800, 100), (1000, 150), (1000, 100), (1200, 150)]:
    CONFIGS.append((f"multilingue + limpeza {chunk}/{ov}", EMBEDDING_MODEL, True, chunk, ov, "denso"))
CONFIGS += [
    ("BM25 800/100", None, True, 800, 100, "bm25"),
    ("híbrido (RRF) 800/100", EMBEDDING_MODEL, True, 800, 100, "hibrido"),
]
# valores de top_k avaliados em cada configuração
TOP_KS = [1, 3, 5]
# número de candidatos de cada ranking, que chega para qualquer top_k e para a fusão
POOL = 20
_contador = itertools.count()  # nome único por coleção, porque o denso e o híbrido partilham modelo e blocos


def positivas():
    """lê do benchmark só as perguntas positivas, que têm documento e página esperados."""
    with open(BENCH, encoding="utf-8") as f:
        return [r for r in csv.DictReader(f, delimiter=";") if r["tipo"].strip().lower() == "positiva"]


def _ranking_denso(col, model, qs):
    """para cada pergunta, devolve os ids dos blocos por ordem de proximidade."""
    res = col.query(query_embeddings=encode([q["pergunta"] for q in qs], model, "query"), n_results=POOL)
    return [[int(i) for i in ids] for ids in res["ids"]]


def avaliar(model, limpar, chunk, ov, estrategia, qs):
    """constrói o índice da configuração, pesquisa todas as perguntas e devolve o número de blocos e as métricas somadas para cada top_k."""
    # a limpeza de cabeçalhos pode ser ligada ou desligada, para medir o seu efeito
    chunks = create_chunks(extract_pages_from_pdfs(clean_headers=limpar), chunk, ov)
    # documento e página de cada bloco, pela mesma ordem dos ids
    meta = [(c["documento"], c["pagina"]) for c in chunks]
    if estrategia in ("denso", "hibrido"):
        col = chromadb.EphemeralClient().create_collection(f"exp_{next(_contador)}", metadata={"hnsw:space": "cosine"})
        col.add(embeddings=encode([c["text"] for c in chunks], model, "passage"), documents=[c["text"] for c in chunks],
                metadatas=[{"documento": d, "pagina": p} for d, p in meta], ids=[str(i) for i in range(len(chunks))])
        denso = _ranking_denso(col, model, qs)
    if estrategia in ("bm25", "hibrido"):
        bm = BM25([c["text"] for c in chunks])
        lex = [bm.top_k(q["pergunta"], POOL) for q in qs]
    # cada estratégia devolve, para a pergunta i, os ids dos blocos por ordem
    rankings = {"denso": lambda i: denso[i], "bm25": lambda i: lex[i],
                "hibrido": lambda i: reciprocal_rank_fusion([denso[i], lex[i]])}[estrategia]
    linhas = []
    # as métricas de todas as perguntas são somadas para cada top_k
    for k in TOP_KS:
        acc = {"hit_doc": 0, "hit_pag": 0, "recall_pag": 0.0, "rr": 0.0}
        for i, q in enumerate(qs):
            m = metricas_recuperacao([meta[j] for j in rankings(i)[:k]], q["doc_esperado"].strip(), parse_paginas(q["pagina_esperada"]))
            for key in acc:
                acc[key] += m[key]
        linhas.append((k, acc))
    return len(chunks), linhas


if __name__ == "__main__":
    qs = positivas()
    rows = []
    for nome, model, limpar, chunk, ov, estrategia in CONFIGS:
        n, linhas = avaliar(model, limpar, chunk, ov, estrategia, qs)
        for k, a in linhas:
            t = len(qs)
            rows.append({"config": nome, "estrategia": estrategia, "modelo": model or "N/A", "limpeza": limpar,
                         "chunk_size": chunk, "overlap": ov, "n_chunks": n, "top_k": k, "n_perguntas": t,
                         "hit_doc_%": round(100 * a["hit_doc"] / t, 1), "hit_pag_%": round(100 * a["hit_pag"] / t, 1),
                         "recall_pag": round(a["recall_pag"] / t, 3), "mrr": round(a["rr"] / t, 3)})
            print(f"{nome:40s} k={k} chunks={n:3d}  doc {rows[-1]['hit_doc_%']:5.1f}%  pág {rows[-1]['hit_pag_%']:5.1f}%  MRR {rows[-1]['mrr']:.3f}")
    # grava uma linha por configuração e por top_k
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
    print(f"\nGuardado em {OUT}")
