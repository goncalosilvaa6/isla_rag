# Fase 3 (16/12/2026): estado, experiências a correr e correções antes da entrega final

## O que foi acrescentado ao código nesta fase
- Configuração alinhada com o relatório (800/100, top_k=3) e modelo Groq fixo.
- Benchmark de 12 para 50 perguntas, com categorias: factual, paráfrase, multi-facto, multi-página, negativa fora do corpus, negativa próxima do tema, injeção.
- Métricas novas: Recall de páginas, MRR, fonte citada (documento e página), factos obrigatórios, fidelidade por juiz LLM, similaridade com avaliador multilingue, latência sem rate limit, repetições com desvio-padrão.
- Baselines: BM25 e híbrido (RRF) na recuperação; LLM sem RAG na geração.
- Interface Streamlit, testes pytest, README, `.env.example`, script de CER/WER do OCR, documentos de IA responsável e bibliografia.

## Estado das experiências (13/12/2026)
- Feito: grelha de recuperação (36 positivas), BM25 e híbrido, `--so-recuperacao`, amostra de geração (19 perguntas), reavaliação das métricas de texto.
- Por fazer (quota diária da Groq): `--juiz`, `--sem-rag`, repetições; transcrever 2 a 3 páginas e correr `python src/ocr_quality.py`.
- Ver `docs/CONFORMIDADE_PROPOSTA.md` para a lista do que falta face à proposta.

## Correções a apresentar no último slide da Fase 3
1. Atualizar o relatório com os resultados do benchmark de 50 perguntas (tabelas 1 e 2 substituídas) e discutir erros por categoria.
2. Acrescentar a secção de IA responsável (usar `docs/IA_RESPONSAVEL.md`) e as referências de `docs/BIBLIOGRAFIA_SUGERIDA.md`.
3. Declarar no relatório que o benchmark foi escrito pelo autor (viés); se possível, pedir 5 a 10 perguntas a um colega.
4. Confirmar autorização para publicar os PDFs no repositório.
5. Conferir o relatório com o Template ISLA: capa, resumo de 200 a 250 palavras (a Fase 2 tem 228), 3 a 6 palavras-chave, Times New Roman 12, espaçamento 1,5, figuras e tabelas numeradas com legenda, citações no estilo autor-ano (APA), bibliografia normalizada. A estrutura em Parte I e Parte II da proposta pode ser mantida como secções do desenvolvimento.
6. Incluir no relatório a comparação crítica de abordagens (RAG vs LLM sem RAG vs pesquisa lexical), exigida na Parte I da proposta.
7. Entrega no Moodle até 31/12/2026 às 11h59; defesa a 06/01/2027.
