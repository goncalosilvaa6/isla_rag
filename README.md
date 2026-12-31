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
| `src/generator.py` | Geração com Groq, prompt com recusa e citação, resposta sem RAG para comparação e juiz de fidelidade |
| `src/evaluate.py` | Benchmark: recuperação, geração, factualidade, por categoria |
| `src/experiments.py` | Experiências de recuperação (modelo, tamanho dos blocos, BM25 e híbrido) |
| `src/historico_fase2.py` | Repetição da recuperação da Fase 2 e das experiências com as 9 perguntas iniciais |
| `src/ocr_quality.py` | Erros do OCR (CER e WER) face a transcrições de referência feitas por IA, sem revisão humana |
| `src/app.py` | Interface Streamlit |
| `data/raw/` | 4 regulamentos em PDF |
| `data/processed/pages.json` | Texto dos regulamentos, já com OCR, guardado em cache |
| `data/benchmark_testes.csv` | 50 perguntas (36 positivas, 14 negativas) com categoria e factos obrigatórios |
| `docs/` | Análise de IA responsável e diagrama da arquitetura |
| `tests/` | Testes unitários (`pytest`), sem rede nem modelos |

## Arquitetura

![Arquitetura do sistema](docs/arquitetura.png)

## Resultados principais

Benchmark de 50 perguntas (36 positivas e 14 negativas), `top_k=3`, recuperação densa.

| Métrica | Com RAG | Sem RAG |
|---|---|---|
| Página correta recuperada | 80,6% | não se aplica |
| Fonte citada corretamente | 63,9% | 0% |
| Factos obrigatórios presentes | 0,64 | 0,27 |
| Recusa com a frase padrão (negativas) | 78,6% | 0% |
| Recusa com qualquer formulação (negativas) | 100% | 28,6% |

Os valores vêm de `data/resultados_rag.csv` e `data/resultados_sem_rag.csv`. A comparação dos modos de recuperação está em
`data/resultados_experiencias.csv`. O ficheiro `data/resultados_juiz.csv` guarda uma primeira amostra de 19 perguntas.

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
python src/vectorstore.py                    # 1. cria o índice (chromadb_storage/, fora do git), com 69 blocos de 800/100
python src/experiments.py                    # 2. experiências de recuperação -> data/resultados_experiencias.csv
python src/evaluate.py --so-recuperacao      # 3a. recuperação, sem Groq (inclui 'factos no contexto')
python src/evaluate.py --reavaliar data/resultados_rag.csv   # recalcula métricas de texto sem gastar tokens
python src/evaluate.py --juiz --saida data/resultados_rag.csv   # 3b. RAG completo com juiz (cerca de 5 min, e --repeticoes 3 triplica o tempo)
python src/evaluate.py --sem-rag --saida data/resultados_sem_rag.csv   # 3c. comparação sem RAG
python src/evaluate.py --so-recuperacao --recuperacao hibrido --saida data/resultados_hibrido.csv   # rápido, sem Groq
python src/evaluate.py --so-recuperacao --recuperacao bm25 --saida data/resultados_bm25.csv
streamlit run src/app.py                     # 4. interface
python -m pytest tests                       # testes (pip install -r requirements-dev.txt)
```

Configuração por variáveis de ambiente (ver `.env.example`). Valores adotados: `CHUNK_SIZE=800`, `CHUNK_OVERLAP=100`,
`TOP_K=3`, modelo Groq fixo `openai/gpt-oss-120b`, embeddings `paraphrase-multilingual-MiniLM-L12-v2`.

## Limites da Groq (plano gratuito)
Os limites por minuto e por dia são partilhados por todos os processos com a mesma chave: **não executes dois `evaluate.py` ao mesmo tempo**.
Se a Groq pedir mais de 2 minutos de espera (limite diário), o `evaluate.py` guarda o progresso e termina. Para continuar, repete o mesmo comando
com `--retomar`. O consumo de tokens baixa com `GROQ_REASONING_EFFORT=low` (por defeito). Para usar outro modelo: `GROQ_MODEL=...`
(regista o modelo no relatório, porque muda os resultados).

Para poupar tokens, `--por-categoria 3` avalia só as 3 primeiras perguntas de cada categoria (19 perguntas). Usa o mesmo valor
com e sem `--sem-rag`, para comparar as mesmas perguntas.

## Métricas

- **Recuperação**: Hit Rate (documento e página), Recall de páginas, MRR.
- **Geração**: fonte citada correta (documento e página), similaridade semântica (avaliador da Fase 2 e multilingue).
- **Factualidade**: factos obrigatórios presentes (automático), fidelidade ao contexto (`--juiz`), recusas corretas
  nas perguntas negativas (fora do corpus, próximas do tema e tentativas de injeção de prompt).
- **Desempenho**: latência de recuperação e de geração, esta última sem as esperas por limite de pedidos.

## Privacidade e limites

A pergunta e os excertos recuperados são enviados à API da Groq. Não introduzir dados pessoais. Ver `docs/IA_RESPONSAVEL.md`.
Os resultados da Fase 2 (formato antigo) estão em `data/resultados_fase2/`.
