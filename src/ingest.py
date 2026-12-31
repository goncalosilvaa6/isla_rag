"""ingestão dos documentos: extração do texto (com OCR nos PDFs digitalizados), limpeza de
cabeçalhos e rodapés repetidos e divisão do texto em blocos."""
import json
import re
import sys
from collections import Counter
from pathlib import Path

from pypdf import PdfReader

sys.path.insert(0, str(Path(__file__).resolve().parent))
from config import RAW_DATA_DIR, PAGES_CACHE, CHUNK_SIZE, CHUNK_OVERLAP

# abaixo deste número de caracteres, a página é tratada como imagem (PDF digitalizado) e vai para OCR
MIN_CHARS_TEXT_LAYER = 50
# uma linha que surge em pelo menos esta fração das páginas do documento é considerada cabeçalho ou rodapé
REPEATED_LINE_RATIO = 0.4
# com poucas páginas não faz sentido procurar linhas repetidas
MIN_PAGES_FOR_REPEAT_DETECTION = 3

# padrões de numeração e de rodapé que mudam de página para página e que por isso não seriam apanhados como linhas repetidas
NOISE_PATTERNS = [
    re.compile(r"^\s*p[áa]gina\s+\d+\s+de\s+\d+\s*$", re.I),   # exemplo: Página 2 de 6
    re.compile(r"^\s*\[?\d+\s*/\s*\d+\]?(\s+\S+/\d{4})?\s*$"),  # exemplo: [2/5] RI/2014
    re.compile(r"^\s*\d{1,3}\s*$"),                             # número de página sozinho numa linha
]


def _ocr_page(pdf_path, page_index):
    """faz OCR de uma página com o Tesseract em português, e exige pytesseract, pypdfium2 e o Tesseract instalado."""
    import pypdfium2 as pdfium
    import pytesseract
    page = pdfium.PdfDocument(str(pdf_path))[page_index]
    image = page.render(scale=300 / 72).to_pil()  # resolução de 300 dpi, suficiente para o Tesseract ler bem
    return pytesseract.image_to_string(image, lang="por")


def _raw_pages(pdf_path):
    """devolve o texto bruto de cada página, com as quebras de linha, e usa OCR quando a página não tem camada de texto."""
    reader = PdfReader(str(pdf_path))
    pages = []
    for i, page in enumerate(reader.pages):
        text = page.extract_text() or ""
        # página quase sem texto mas com imagem é uma digitalização, por isso precisa de OCR
        if len(text.strip()) < MIN_CHARS_TEXT_LAYER and len(page.images) > 0:
            text = _ocr_page(pdf_path, i)
        pages.append(text)
    return pages


def _normalize_line(line):
    """chave para comparar linhas: minúsculas, sem dígitos nem pontuação, o que tolera pequenos erros do OCR."""
    return re.sub(r"[\W\d_]+", " ", line.lower()).strip()


def remove_repeated_lines(pages):
    """remove cabeçalhos e rodapés, que são linhas repetidas em várias páginas, e os padrões de numeração."""
    # só se procuram linhas repetidas em documentos com páginas suficientes
    repeated = set()
    if len(pages) >= MIN_PAGES_FOR_REPEAT_DETECTION:
        counts = Counter()
        for text in pages:
            counts.update({_normalize_line(l) for l in text.splitlines() if len(_normalize_line(l)) > 3})
        # uma linha conta como repetida se aparecer numa fração mínima das páginas, e no mínimo em duas
        limite = max(2, REPEATED_LINE_RATIO * len(pages))
        repeated = {k for k, v in counts.items() if v >= limite}

    cleaned = []
    for text in pages:
        kept = []
        for line in text.splitlines():
            if any(p.match(line) for p in NOISE_PATTERNS):
                continue
            if _normalize_line(line) in repeated:
                continue
            kept.append(line)
        # junta tudo numa só linha, com um único espaço entre palavras, como na Fase 2
        cleaned.append(re.sub(r"\s+", " ", " ".join(kept)).strip())
    return cleaned


def extract_pages_from_pdfs(pdf_folder=RAW_DATA_DIR, use_cache=True, clean_headers=True):
    """lê os PDFs e devolve uma lista de páginas, cada uma com o texto, o documento e a página física (a contar de 1).

    o texto bruto, já com OCR, fica em cache em data/processed/pages.json. a limpeza
    de cabeçalhos é sempre aplicada depois, para poder ser ligada ou desligada nos testes.
    """
    pdf_folder = Path(pdf_folder)
    if not pdf_folder.exists():
        raise FileNotFoundError(f"A pasta {pdf_folder} não existe.")

    if use_cache and PAGES_CACHE.exists():
        raw = json.loads(PAGES_CACHE.read_text(encoding="utf-8"))
    else:
        raw = {}
        for pdf in sorted(pdf_folder.glob("*.pdf")):
            raw[pdf.name] = _raw_pages(pdf)
        PAGES_CACHE.parent.mkdir(parents=True, exist_ok=True)
        PAGES_CACHE.write_text(json.dumps(raw, ensure_ascii=False, indent=1), encoding="utf-8")

    documents = []
    for nome, pages in raw.items():
        pages = remove_repeated_lines(pages) if clean_headers else [re.sub(r"\s+", " ", p).strip() for p in pages]
        for num, text in enumerate(pages, start=1):
            if text:
                documents.append({"text": text, "documento": nome, "pagina": num})
    return documents


def create_chunks(documents, chunk_size=CHUNK_SIZE, chunk_overlap=CHUNK_OVERLAP):
    """divide o texto de cada página em blocos de chunk_size caracteres, com sobreposição entre blocos seguidos."""
    chunks = []
    # cada bloco começa chunk_size menos a sobreposição depois do anterior
    passo = chunk_size - chunk_overlap
    for doc in documents:
        text = doc["text"]
        start = 0
        while start < len(text):
            end = start + chunk_size
            chunks.append({
                "text": text[start:end],
                "documento": doc["documento"],
                "pagina": doc["pagina"],
                "start_char": start,
                "end_char": min(end, len(text)),
            })
            if end >= len(text):  # evita um último bloco que seria só a sobreposição do anterior
                break
            start += passo
    return chunks


if __name__ == "__main__":
    pages = extract_pages_from_pdfs()
    print(f"{len(pages)} páginas com texto.")
    chunks = create_chunks(pages)
    print(f"{len(chunks)} blocos (tamanho={CHUNK_SIZE}, sobreposição={CHUNK_OVERLAP}).")
    for c in chunks[:2]:
        print(f"\n{c['documento']} p.{c['pagina']} ({len(c['text'])} car.): {c['text'][:200]}...")
