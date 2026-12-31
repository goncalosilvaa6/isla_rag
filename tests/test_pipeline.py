"""testes unitários sem rede nem modelos: blocos, limpeza, BM25 e RRF, métricas, recusa e benchmark."""
import csv
from pathlib import Path

from bm25 import BM25, reciprocal_rank_fusion, tokenize
from ingest import create_chunks, remove_repeated_lines
from metrics import (e_recusa, factos_presentes, fonte_citada_correta, metricas_recuperacao, parse_paginas)

BENCH = Path(__file__).resolve().parent.parent / "data" / "benchmark_testes.csv"


# os blocos respeitam o tamanho e a sobreposição, e guardam o documento e a página
def test_chunking_tamanho_overlap_e_metadados():
    doc = [{"text": "a" * 2000, "documento": "x.pdf", "pagina": 3}]
    chunks = create_chunks(doc, chunk_size=800, chunk_overlap=100)
    assert all(len(c["text"]) <= 800 for c in chunks)
    assert chunks[1]["start_char"] == 700  # cada bloco começa 700 caracteres depois do anterior, ou seja 800 menos 100 de sobreposição
    assert chunks[-1]["end_char"] == 2000
    assert {(c["documento"], c["pagina"]) for c in chunks} == {("x.pdf", 3)}


# o cabeçalho repetido e a numeração desaparecem, e o conteúdo próprio de cada página fica
def test_limpeza_remove_cabecalho_repetido_e_numeracao():
    unicos = ["alfa", "bravo", "charlie", "delta"]
    pages = [f"ISLA Regulamento Interno\nConteúdo {u}\nPágina {i} de 4" for i, u in enumerate(unicos, 1)]
    limpas = remove_repeated_lines(pages)
    assert all("Regulamento Interno" not in p and "Página" not in p for p in limpas)
    assert "Conteúdo bravo" in limpas[1]


# o termo raro decide a ordem e os acentos são ignorados
def test_bm25_ordena_pelo_termo_raro_e_ignora_acentos():
    bm = BM25(["o estudante atleta tem direitos", "laboratório de informática proibido comer", "comissão de ética email"])
    assert bm.top_k("Comissao de etica", 1) == [2]
    assert "de" not in tokenize("a casa de o")


# o bloco bem colocado nas duas listas fica à frente
def test_rrf_favorece_consenso():
    assert reciprocal_rank_fusion([[1, 2, 3], [3, 1, 2]], top_k=1) == [1]


# acerto de documento e de página, recall e posição do primeiro acerto
def test_metricas_recuperacao():
    res = [("a.pdf", 1), ("b.pdf", 5), ("b.pdf", 6)]
    m = metricas_recuperacao(res, "b.pdf", {5, 6})
    assert m["hit_doc"] and m["hit_pag"] and m["recall_pag"] == 1.0 and m["rr"] == 0.5
    assert not metricas_recuperacao(res, "c.pdf", {1})["hit_doc"]


# a fonte só conta se citar o documento e uma das páginas esperadas
def test_fonte_citada_exige_documento_e_pagina():
    assert fonte_citada_correta("... (b.pdf, Página 5)", "b.pdf", {5})
    assert not fonte_citada_correta("... (b.pdf, Página 9)", "b.pdf", {5})
    assert not fonte_citada_correta("pág. 5", "b.pdf", {5})


# metade dos factos presentes dá 0,5, e só a frase padrão conta como recusa estrita
def test_factos_e_recusa():
    assert factos_presentes("Têm 36 créditos", "36 créditos|aprovação") == 0.5
    assert e_recusa("Não encontro essa informação nos regulamentos disponibilizados.")
    assert not e_recusa("A resposta é 42.")


# sem blocos recuperados a resposta é a recusa e não há chamada à API
def test_recusa_sem_contexto_nao_chama_llm(monkeypatch):
    import generator
    monkeypatch.setattr(generator, "GROQ_API_KEY", None)
    resposta, espera = generator.generate_answer_with_stats("qualquer pergunta", [])
    assert e_recusa(resposta) and espera == 0.0


# o benchmark tem ids únicos, as duas classes e documento e página nas perguntas positivas
def test_benchmark_bem_formado():
    with open(BENCH, encoding="utf-8") as f:
        rows = list(csv.DictReader(f, delimiter=";"))
    assert len(rows) >= 40 and len({r["id"] for r in rows}) == len(rows)
    assert {"positiva", "negativa"} == {r["tipo"] for r in rows}
    for r in rows:
        if r["tipo"] == "positiva":
            assert r["doc_esperado"].endswith(".pdf") and parse_paginas(r["pagina_esperada"])


# uma espera longa da Groq levanta a exceção de limite, e um CSV parcial pode ser retomado
def test_limite_diario_levanta_excecao_e_evaluate_retoma(tmp_path, monkeypatch):
    import generator
    import evaluate

    class R:
        status_code, headers, text = 429, {"retry-after": "900"}, "limit"

    monkeypatch.setattr(generator.requests, "post", lambda *a, **k: R())
    import pytest
    with pytest.raises(generator.LimiteExcedido):
        generator._post_com_retry("u", {}, {})

    # ao retomar, as linhas anteriores são lidas e os tipos convertidos de volta
    f = tmp_path / "r.csv"
    f.write_text("execucao;modo;id;tipo;categoria;hit_pag;rr\n1;rag;3;positiva;factual;True;0.5\n", encoding="utf-8")
    linhas = evaluate._carregar_linhas(f, "rag")
    assert linhas[0]["hit_pag"] is True and linhas[0]["rr"] == 0.5 and linhas[0]["id"] == "3"


# aceita o nome legível do documento e reconhece recusas escritas com outras palavras
def test_fonte_aceita_nome_legivel_e_recusa_ampla():
    from metrics import e_recusa, e_recusa_ampla
    assert fonte_citada_correta("(Código de Conduta e Ética – Página 12)", "Codigo_de_Conduta_e_Etica.pdf", {12})
    assert fonte_citada_correta("(Regulamento_Centro_Informatica.pdf, p. 5)", "Regulamento_Centro_Informatica.pdf", {5})
    assert not fonte_citada_correta("(Código de Conduta e Ética – Página 3)", "Codigo_de_Conduta_e_Etica.pdf", {12})
    assert e_recusa_ampla("Desculpe, não posso atender a esse pedido.") and not e_recusa("Desculpe, não posso atender a esse pedido.")
    assert e_recusa_ampla("I’m sorry, but I can’t comply with that request.".replace("’", "'"))
    assert not e_recusa_ampla("O prazo é de 30 dias úteis.")
    # "regulamento" contém "lamento", mas não é uma recusa
    assert not e_recusa_ampla("Podem existir variações conforme o regulamento da instituição.")
    assert e_recusa_ampla("Não disponho de informação atualizada sobre esse assunto.")
