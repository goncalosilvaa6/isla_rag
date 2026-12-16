"""codificação de textos com sentence transformers, partilhada pela indexação, pela pesquisa e pelas experiências."""
from sentence_transformers import SentenceTransformer
from config import e5_prefix

# modelos já carregados, para não os carregar outra vez
_MODELS = {}


def get_model(model_name):
    """devolve o modelo pedido, carregando o apenas na primeira vez."""
    if model_name not in _MODELS:
        _MODELS[model_name] = SentenceTransformer(model_name)
    return _MODELS[model_name]


def encode(texts, model_name, kind="passage"):
    """converte textos em vetores normalizados. o tipo é passage para os blocos e query para as perguntas, o que só importa nos modelos e5."""
    prefix = e5_prefix(model_name, kind)
    vecs = get_model(model_name).encode([prefix + t for t in texts], normalize_embeddings=True, show_progress_bar=False)
    return vecs.tolist()
