"""mede a qualidade do OCR (CER e WER), comparando as páginas do pages.json com transcrições de referência.

passos:
1. criar em data/ocr_referencia um ficheiro por página, com o nome do PDF sem extensão, depois _p e o número da página,
   com a transcrição de referência dessa página (o pages.json usa páginas físicas, a contar de 1).
2. executar python src/ocr_quality.py, que mostra o CER e o WER de cada página e a média, e grava data/resultados_ocr.csv.

o CER é a distância de Levenshtein entre caracteres a dividir pelo número de caracteres da referência, depois de normalizar os espaços.
o WER faz o mesmo com palavras."""
import csv
import json
import re
from pathlib import Path

from config import BASE_DIR, PAGES_CACHE

REF_DIR = BASE_DIR / "data" / "ocr_referencia"
OUT = BASE_DIR / "data" / "resultados_ocr.csv"


def levenshtein(a, b):
    """distância de edição mínima entre duas sequências, contando inserções, remoções e trocas."""
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        cur = [i]
        for j, cb in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (ca != cb)))
        prev = cur
    return prev[-1]


def _norm(t):
    """junta todos os espaços e quebras de linha num só espaço."""
    return re.sub(r"\s+", " ", t).strip()


def cer(ref, hip):
    """taxa de erro de caracteres do texto lido face à referência."""
    ref, hip = _norm(ref), _norm(hip)
    return levenshtein(ref, hip) / max(1, len(ref))


def wer(ref, hip):
    """taxa de erro de palavras do texto lido face à referência."""
    r, h = _norm(ref).split(), _norm(hip).split()
    return levenshtein(r, h) / max(1, len(r))


if __name__ == "__main__":
    # texto lido pelo OCR, guardado em cache por ingest.py
    pages = json.loads(Path(PAGES_CACHE).read_text(encoding="utf-8"))
    rows = []
    # cada ficheiro de referência indica o PDF e a página no próprio nome
    for ref_file in sorted(REF_DIR.glob("*_p*.txt")):
        m = re.match(r"(.+)_p(\d+)$", ref_file.stem)
        if not m or f"{m[1]}.pdf" not in pages:
            continue
        # hip é o texto que o OCR leu da página, e ref é a transcrição de referência
        hip = pages[f"{m[1]}.pdf"][int(m[2]) - 1]
        ref = ref_file.read_text(encoding="utf-8")
        rows.append({"documento": f"{m[1]}.pdf", "pagina": int(m[2]), "cer": round(cer(ref, hip), 4), "wer": round(wer(ref, hip), 4)})
        print(rows[-1])
    if not rows:
        raise SystemExit(f"Sem referências em {REF_DIR}. Cria a transcrição de 2 ou 3 páginas, como explicado no início deste ficheiro.")
    print(f"CER médio {sum(r['cer'] for r in rows)/len(rows):.4f} | WER médio {sum(r['wer'] for r in rows)/len(rows):.4f}")
    with open(OUT, "w", encoding="utf-8", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), delimiter=";")
        w.writeheader()
        w.writerows(rows)
