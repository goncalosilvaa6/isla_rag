"""repete, só para a recuperação e sem Groq, os valores históricos do relatório com as 9 perguntas positivas do benchmark inicial.
execução, na raiz do projeto: python src/historico_fase2.py
escreve dois ficheiros em data/resultados_fase2:
  recuperacao_sem_ocr.csv     Tabela 5, colunas da Fase 2 (PDFs lidos sem OCR)
  experiencias_9_questoes.csv Tabela 6 (modelo, limpeza e tamanho dos blocos, com OCR)"""
import csv
import re

from pypdf import PdfReader

import experiments as ex
from config import BASE_DIR, BASELINE_EMBEDDING_MODEL, RAW_DATA_DIR

PASTA = BASE_DIR / "data" / "resultados_fase2"
# as 12 perguntas iniciais são os ids 1 a 12 do benchmark atual, e as positivas são os ids 1 a 9
IDS_INICIAIS = {str(i) for i in range(1, 10)}


def paginas_sem_ocr(clean_headers=False):
    """lê os PDFs só com o pypdf, como na Fase 2, pelo que as páginas digitalizadas ficam sem texto."""
    paginas = []
    for pdf in sorted(RAW_DATA_DIR.glob("*.pdf")):
        for num, pagina in enumerate(PdfReader(str(pdf)).pages, start=1):
            texto = re.sub(r"\s+", " ", pagina.extract_text() or "").strip()
            if texto:
                paginas.append({"text": texto, "documento": pdf.name, "pagina": num})
    return paginas


def medir(configs, perguntas):
    """avalia cada configuração com k=3 e k=5 e devolve uma linha por resultado."""
    linhas = []
    for nome, modelo, limpar, bloco, sobreposicao, estrategia in configs:
        n, resultados = ex.avaliar(modelo, limpar, bloco, sobreposicao, estrategia, perguntas)
        for k, r in resultados:
            if k == 1:
                continue
            linhas.append({"config": nome, "modelo": modelo, "limpeza": limpar, "chunk_size": bloco, "overlap": sobreposicao,
                           "n_chunks": n, "top_k": k, "n_perguntas": len(perguntas), "hit_doc": r["hit_doc"], "hit_pag": r["hit_pag"]})
            print(f"{nome:40s} k={k} blocos={n:3d} documento {r['hit_doc']}/{len(perguntas)} página {r['hit_pag']}/{len(perguntas)}")
    return linhas


def gravar(nome, linhas):
    """grava as linhas num CSV separado por ponto e vírgula, como os restantes resultados."""
    PASTA.mkdir(parents=True, exist_ok=True)
    with open(PASTA / nome, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(linhas[0]), delimiter=";")
        w.writeheader()
        w.writerows(linhas)
    print(f"Guardado em {PASTA / nome}\n")


if __name__ == "__main__":
    perguntas = [q for q in ex.positivas() if q["id"] in IDS_INICIAIS]
    print("Tabela 6, com OCR")
    gravar("experiencias_9_questoes.csv", medir([c for c in ex.CONFIGS if c[5] == "denso"], perguntas))
    print("Tabela 5, Fase 2 sem OCR")
    ex.extract_pages_from_pdfs = paginas_sem_ocr
    gravar("recuperacao_sem_ocr.csv", medir([("Fase 2 sem OCR", BASELINE_EMBEDDING_MODEL, False, 500, 50, "denso")], perguntas))
