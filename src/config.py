"""configuração central e reprodutível: modelo de embeddings, tamanho dos blocos, parâmetros da geração e caminhos."""
import os
from pathlib import Path

# pasta raiz do projeto, um nível acima de src
BASE_DIR = Path(__file__).resolve().parent.parent
# pasta com os PDFs originais dos regulamentos
RAW_DATA_DIR = BASE_DIR / "data" / "raw"
# cache do texto extraído, incluindo o OCR dos PDFs digitalizados, para não repetir o OCR
PAGES_CACHE = BASE_DIR / "data" / "processed" / "pages.json"
# base de dados vetorial local, criada por vectorstore.py e ignorada pelo git
CHROMA_PATH = str(BASE_DIR / "chromadb_storage")
COLLECTION_NAME = "isla_regulamentos"

# modelo de embeddings multilingue, que cobre o português, e que pode ser trocado pela variável de ambiente EMBEDDING_MODEL
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "paraphrase-multilingual-MiniLM-L12-v2")
BASELINE_EMBEDDING_MODEL = "all-MiniLM-L6-v2"  # modelo da Fase 2, usado só para comparação

# valores adotados no relatório: blocos de 800 caracteres com sobreposição de 100 e três excertos por pergunta, que só devem ser alterados por variável de ambiente
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", "800"))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", "100"))
TOP_K = int(os.getenv("TOP_K", "3"))
TEMPERATURA = float(os.getenv("TEMPERATURA", "0.1"))

# modelo da Groq fixo, para os resultados poderem ser repetidos. o valor auto escolhe o modelo automaticamente, mas não é recomendado
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
# esforço de raciocínio dos modelos da Groq, em que low gasta menos tokens (há limites diários) e um valor vazio usa o que a API tem por defeito
GROQ_REASONING_EFFORT = os.getenv("GROQ_REASONING_EFFORT", "low")
# máximo de tokens gerados em cada resposta
GROQ_MAX_TOKENS = int(os.getenv("GROQ_MAX_TOKENS", "1024"))
# se a Groq pedir uma espera maior do que este valor, em segundos, é sinal de que o limite diário acabou e o melhor é parar e retomar mais tarde
GROQ_MAX_ESPERA = float(os.getenv("GROQ_MAX_ESPERA", "120"))
# modelo usado como juiz de fidelidade, por defeito o mesmo da geração
GROQ_JUDGE_MODEL = os.getenv("GROQ_JUDGE_MODEL", GROQ_MODEL)


def e5_prefix(model_name, kind):
    """devolve o prefixo exigido pelos modelos e5 ("query: " ou "passage: ") e uma cadeia vazia nos restantes modelos."""
    if "e5" in model_name.lower():
        return "query: " if kind == "query" else "passage: "
    return ""
