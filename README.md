# Assistente RAG para os regulamentos do ISLA-Gaia

Trabalho individual de Inteligência Artificial (ISLA-Gaia, 2026/2027), tema 7: RAG com corpus próprio, chunking,
embeddings, recuperação e resposta com fonte citada (documento e página). A avaliação separa **recuperação**,
**geração** e **factualidade**.

## Estrutura

| Caminho | Conteúdo |
|---|---|
| `src/ingest.py` | Extração de texto (OCR se necessário), limpeza de cabeçalhos, chunking |
| `src/vectorstore.py` | Embeddings e índice ChromaDB (cosseno) |
| `src/retriever.py` | Recuperação `denso`, `bm25` ou `hibrido` (RRF) |
| `src/generator.py` | Geração com Groq, prompt com recusa e citação, baseline sem RAG, juiz de fidelidade |
| `src/evaluate.py` | Benchmark: recuperação, geração, factualidade, por categoria |
| `src/experiments.py` | Grelha de experiências de recuperação (modelo, chunks, BM25, híbrido) |
| `src/ocr_quality.py` | CER/WER do OCR contra transcrições manuais |
| `src/app.py` | Interface Streamlit |
| `data/raw/` | 4 regulamentos em PDF; `data/processed/pages.json` = texto OCR em cache |
| `data/benchmark_testes.csv` | 50 perguntas (36 positivas, 14 negativas) com categoria e factos obrigatórios |
| `docs/` | IA responsável, bibliografia sugerida, plano e correções |
| `tests/` | Testes unitários (`pytest`), sem rede nem modelos |

## Instalação (Python 3.11+)

```bash
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env                                   # preencher GROQ_API_KEY
```

O OCR só é necessário se apagares `data/processed/pages.json`:
`pip install -r requirements-ocr.txt` e instalar o Tesseract com o idioma `por`.

## Execução (por esta ordem)

```bash
python src/vectorstore.py                    # 1. cria o índice (chromadb_storage/, não versionado); 69 chunks com 800/100
python src/experiments.py                    # 2. experiências de recuperação -> data/resultados_experiencias.csv
python src/evaluate.py --so-recuperacao      # 3a. recuperação, sem Groq (inclui 'factos no contexto')
python src/evaluate.py --reavaliar data/resultados_rag.csv   # recalcula métricas de texto sem gastar tokens
python src/evaluate.py --juiz --saida data/resultados_rag.csv   # 3b. RAG completo com juiz (~5 min; --repeticoes 3 triplica)
python src/evaluate.py --sem-rag --saida data/resultados_sem_rag.csv   # 3c. baseline sem RAG
python src/evaluate.py --so-recuperacao --recuperacao hibrido --saida data/resultados_hibrido.csv   # instantâneo (sem Groq)
python src/evaluate.py --so-recuperacao --recuperacao bm25 --saida data/resultados_bm25.csv
streamlit run src/app.py                     # 4. interface
python -m pytest tests                       # testes (pip install -r requirements-dev.txt)
```

Configuração por variáveis de ambiente (ver `.env.example`). Valores adotados: `CHUNK_SIZE=800`, `CHUNK_OVERLAP=100`,
`TOP_K=3`, modelo Groq fixo `openai/gpt-oss-120b`, embeddings `paraphrase-multilingual-MiniLM-L12-v2`.

## Limites da Groq (plano gratuito)
Os limites por minuto e por dia são partilhados por todos os processos com a mesma chave: **não corras dois `evaluate.py` ao mesmo tempo**.
Se a Groq pedir mais de 2 minutos de espera (limite diário), o `evaluate.py` guarda o progresso e pára; retoma depois com o mesmo comando
acrescentando `--retomar`. O consumo de tokens baixa com `GROQ_REASONING_EFFORT=low` (por defeito). Para usar outro modelo: `GROQ_MODEL=...`
(regista o modelo no relatório, porque muda os resultados).

Para poupar tokens, `--por-categoria 3` avalia só as 3 primeiras perguntas de cada categoria (19 perguntas); usar o mesmo valor
no RAG e no `--sem-rag` para comparar as mesmas perguntas.

## Métricas

- **Recuperação**: Hit Rate (documento e página), Recall de páginas, MRR.
- **Geração**: fonte citada correta (documento e página), similaridade semântica (avaliador da Fase 2 e multilingue).
- **Factualidade**: factos obrigatórios presentes (automático), fidelidade ao contexto (`--juiz`), recusas corretas
  nas perguntas negativas (fora do corpus, próximas do tema e tentativas de prompt injection).
- **Desempenho**: latência de recuperação e de geração, esta última sem esperas de rate limit.

## Privacidade e limites

A pergunta e os excertos recuperados são enviados à API da Groq. Não introduzir dados pessoais. Ver `docs/IA_RESPONSAVEL.md`.
Os resultados da Fase 2 (formato antigo) estão em `data/resultados_fase2/`.
