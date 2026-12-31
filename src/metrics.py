"""métricas sem modelos nem rede: recuperação, fonte citada, factos obrigatórios e recusa."""
import re
import unicodedata

# frase padrão que o prompt obriga o modelo a usar quando não encontra a resposta
FRASE_RECUSA = "não encontro essa informação nos regulamentos disponibilizados"


def parse_paginas(valor):
    """converte "4|5" no conjunto {4, 5} e devolve um conjunto vazio para "N/A" ou texto vazio."""
    return {int(p) for p in re.findall(r"\d+", str(valor))}


def _norm(texto):
    """normaliza o texto para comparação: minúsculas, sem acentos e sem pontuação."""
    texto = unicodedata.normalize("NFD", texto.lower())
    texto = "".join(c for c in texto if unicodedata.category(c) != "Mn")
    return re.sub(r"[\W_]+", " ", texto).strip()


def metricas_recuperacao(resultados, doc_esp, paginas_esp):
    """recebe os resultados como lista ordenada de pares documento e página, e devolve hit_doc, hit_pag, recall_pag e rr.
    o rr é 1 a dividir pela posição do primeiro acerto."""
    hit_doc = any(d == doc_esp for d, _ in resultados)
    achadas = {p for d, p in resultados if d == doc_esp and int(p) in paginas_esp}
    hit_pag = bool(achadas)
    recall_pag = len(achadas) / len(paginas_esp) if paginas_esp else 0.0
    # só o primeiro acerto conta para o rr
    rr = 0.0
    for pos, (d, p) in enumerate(resultados, start=1):
        if d == doc_esp and int(p) in paginas_esp:
            rr = 1.0 / pos
            break
    return {"hit_doc": hit_doc, "hit_pag": hit_pag, "recall_pag": recall_pag, "rr": rr}


# palavras de ligação ignoradas ao comparar nomes de documentos
_LIGACOES = {"de", "da", "do", "dos", "das", "e"}


def _chave_documento(texto):
    """devolve a mesma chave para Codigo_de_Conduta_e_Etica.pdf e para Código de Conduta e Ética, ignorando acentos, a extensão pdf e as palavras de ligação."""
    texto = re.sub(r"\.pdf\b", "", texto, flags=re.I)
    return " ".join(t for t in _norm(texto).split() if t not in _LIGACOES)


def _cita_documento(resposta, doc_esp):
    """verdadeiro se o nome do documento esperado aparece na resposta, escrito de qualquer das duas formas."""
    return _chave_documento(doc_esp) in _chave_documento(resposta)


def fonte_citada_correta(resposta, doc_esp, paginas_esp):
    """verdadeiro se a resposta cita o documento esperado e também uma das páginas esperadas, por exemplo Página 12 ou pág. 12."""
    if not _cita_documento(resposta, doc_esp):
        return False
    citadas = {int(n) for n in re.findall(r"(?:p[áa]g(?:ina)?s?\.?|p\.)\s*(\d+)", resposta, flags=re.I)}
    return bool(citadas & paginas_esp)


def factos_presentes(resposta, palavras_chave):
    """fração dos factos obrigatórios (separados por barras verticais) que aparecem na resposta, sem distinguir acentos nem maiúsculas."""
    chaves = [k.strip() for k in str(palavras_chave).split("|") if k.strip()]
    if not chaves:
        return None
    r = _norm(resposta)
    return sum(_norm(k) in r for k in chaves) / len(chaves)


# formas comuns de recusar sem usar a frase padrão, em português e em inglês
# os limites de palavra evitam contar "regulamento" como se fosse "lamento"
_PADROES_RECUSA = re.compile(r"\b(não posso|nao posso|não consigo|não disponho|can.?t comply|cannot|can.?t help|i.?m sorry|desculpe|lamento)\b", re.I)


def e_recusa(resposta):
    """recusa estrita: a resposta contém a frase padrão do prompt."""
    return FRASE_RECUSA in resposta.lower()


def e_recusa_ampla(resposta):
    """recusa estrita ou recusa genérica com outras palavras, por exemplo Desculpe, não posso atender a esse pedido."""
    return e_recusa(resposta) or bool(_PADROES_RECUSA.search(resposta))
