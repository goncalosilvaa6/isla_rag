"""pesquisa dos blocos mais relevantes em três modos: denso (embeddings), lexical (BM25) e híbrido (fusão RRF)."""
import chromadb
from bm25 import BM25, reciprocal_rank_fusion
from config import CHROMA_PATH, COLLECTION_NAME, TOP_K
from embeddings import encode

_COLLECTION = None
_BM25 = None  # índice BM25 com os ids, os textos e os metadados, construído uma só vez a partir da coleção

# estratégias de recuperação disponíveis
MODOS = ("denso", "bm25", "hibrido")


def get_vector_collection():
    """carrega a coleção do ChromaDB só na primeira chamada."""
    global _COLLECTION
    if _COLLECTION is None:
        _COLLECTION = chromadb.PersistentClient(path=CHROMA_PATH).get_collection(name=COLLECTION_NAME)
    return _COLLECTION


def _dense(collection, query, n):
    """pesquisa por proximidade de embeddings (distância cosseno) no ChromaDB."""
    # o modelo vem dos metadados do índice, para a pergunta e os blocos usarem o mesmo
    model_name = (collection.metadata or {}).get("embedding_model")
    if model_name is None:
        raise RuntimeError("Índice sem 'embedding_model'. Reconstrói-o com: python src/vectorstore.py")
    r = collection.query(query_embeddings=encode([query], model_name, kind="query"), n_results=n)
    return [
        {"id": i, "text": d, "documento": m["documento"], "pagina": m["pagina"], "distancia": dist}
        for i, d, m, dist in zip(r["ids"][0], r["documents"][0], r["metadatas"][0], r["distances"][0])
    ]


def _bm25_index(collection):
    """constrói o índice BM25 na primeira chamada e reaproveita esse índice nas seguintes."""
    global _BM25
    if _BM25 is None:
        data = collection.get()
        _BM25 = (BM25(data["documents"]), data["ids"], data["documents"], data["metadatas"])
    return _BM25


def _lexical(collection, query, n):
    """pesquisa lexical (BM25) sobre os textos da coleção."""
    bm, ids, docs, metas = _bm25_index(collection)
    scores = bm.scores(query)
    return [
        {"id": ids[i], "text": docs[i], "documento": metas[i]["documento"], "pagina": metas[i]["pagina"], "distancia": None, "bm25": scores[i]}
        for i in bm.top_k(query, n)
    ]


def search_relevant_chunks(query, top_k=TOP_K, modo="denso"):
    """devolve os top_k blocos mais relevantes. o modo é denso (por defeito), bm25 ou hibrido."""
    collection = get_vector_collection()
    if modo == "denso":
        return _dense(collection, query, top_k)
    if modo == "bm25":
        return _lexical(collection, query, top_k)
    if modo == "hibrido":
        # a fusão precisa de mais candidatos do que os pedidos, por isso cada método devolve uma lista maior
        pool = max(20, top_k * 4)
        dense, lex = _dense(collection, query, pool), _lexical(collection, query, pool)
        por_id = {c["id"]: c for c in lex} | {c["id"]: c for c in dense}  # se um bloco aparece nos dois métodos, fica a versão densa, que traz a distância
        return [por_id[i] for i in reciprocal_rank_fusion([[c["id"] for c in dense], [c["id"] for c in lex]], top_k=top_k)]
    raise ValueError(f"modo inválido: {modo} (usar {MODOS})")


if __name__ == "__main__":
    # exemplo de pesquisa para testar o módulo
    q = "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?"
    for i, c in enumerate(search_relevant_chunks(q, top_k=3), start=1):
        print(f"#{i} | Distância: {c['distancia']:.4f} | {c['documento']} (Pág. {c['pagina']})")
        print(f"Excerto: {c['text'][:180]}...\n")
