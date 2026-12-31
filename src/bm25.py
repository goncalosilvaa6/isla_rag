"""implementação própria do BM25 (Robertson e Zaragoza, 2009), sem dependências externas.
serve de base lexical e de componente da recuperação híbrida (Reciprocal Rank Fusion)."""
import math
import re
import unicodedata
from collections import Counter

# lista mínima de palavras vazias do português, suficiente para uma base lexical
STOPWORDS = set("""a o as os um uma uns umas de do da dos das em no na nos nas por para com sem sob sobre ao aos à às
e ou que se qual quais quem quando onde como é são foi ser ter tem têm há mais menos não sim pelo pela pelos pelas
este esta estes estas esse essa isso isto num numa seu sua seus suas""".split())


def _strip_accents(text):
    """remove os acentos, para que ética e etica sejam tratadas como a mesma palavra."""
    return "".join(c for c in unicodedata.normalize("NFD", text) if unicodedata.category(c) != "Mn")


def tokenize(text):
    """converte o texto em termos: minúsculas, sem acentos, só letras e números e sem palavras vazias."""
    text = _strip_accents(text.lower())
    return [t for t in re.findall(r"[a-z0-9]+", text) if t not in STOPWORDS and len(t) > 1]


class BM25:
    """índice BM25 sobre uma lista de textos. o k1 controla a saturação da frequência do termo e o b a normalização pelo tamanho do documento."""

    def __init__(self, documents, k1=1.5, b=0.75):
        self.k1, self.b = k1, b
        self.tokens = [tokenize(d) for d in documents]
        # frequência de cada termo em cada documento e tamanho de cada documento
        self.tf = [Counter(t) for t in self.tokens]
        self.dl = [len(t) for t in self.tokens]
        self.avgdl = (sum(self.dl) / len(self.dl)) if self.dl else 0.0
        n = len(self.tokens)
        # o idf dá mais peso aos termos raros, e esta variante nunca produz valores negativos
        df = Counter(term for t in self.tokens for term in set(t))
        self.idf = {term: math.log(1 + (n - f + 0.5) / (f + 0.5)) for term, f in df.items()}

    def scores(self, query):
        """pontuação BM25 de cada documento para a pergunta."""
        q = tokenize(query)
        out = []
        for tf, dl in zip(self.tf, self.dl):
            s = 0.0
            for term in q:
                f = tf.get(term, 0)
                if f:
                    s += self.idf[term] * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * dl / self.avgdl))
            out.append(s)
        return out

    def top_k(self, query, k):
        """índices dos k documentos com melhor pontuação."""
        sc = self.scores(query)
        return sorted(range(len(sc)), key=lambda i: -sc[i])[:k]


def reciprocal_rank_fusion(rankings, k=60, top_k=None):
    """funde várias listas ordenadas de ids (Cormack et al., 2009) e devolve os ids por pontuação decrescente.
    cada lista dá a cada id 1 a dividir por k mais a sua posição, e as pontuações são somadas."""
    score = Counter()
    for ranking in rankings:
        for pos, idx in enumerate(ranking, start=1):
            score[idx] += 1.0 / (k + pos)
    # em caso de empate fica primeiro o id mais baixo, para o resultado ser sempre o mesmo
    fused = [i for i, _ in sorted(score.items(), key=lambda kv: (-kv[1], kv[0]))]
    return fused[:top_k] if top_k else fused
