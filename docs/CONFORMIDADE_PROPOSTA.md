# Conformidade com a Proposta de Trabalho (estado em 13/12/2026)

Legenda: OK = cumprido; PARCIAL = falta completar; FALTA = por fazer.

## Elementos a entregar
| Exigência da proposta | Estado | Nota |
|---|---|---|
| Relatório final em PDF, template ISLA, citações e referências normalizadas | PARCIAL | Existe o relatório da Fase 2 no template; falta o relatório final (ver abaixo) |
| Código-fonte, ficheiros de configuração, `requirements.txt` e README | OK | README, `.env.example`, requirements separados, 11 testes |
| Dados ou instruções de acesso, sem expor chaves, credenciais ou dados pessoais | PARCIAL | A chave da Groq está no histórico do git (1.º commit, `src/generator.py`). Revogar e criar nova. Confirmar autorização para publicar os PDFs |
| Apresentação em PowerPoint e demonstração | OK | Decks das fases 1, 2 e 3; demonstração com `streamlit run src/app.py` |

## Estrutura do relatório
| Secção da proposta | Estado | O que falta |
|---|---|---|
| I. Enquadramento, motivação, problema, objetivos, questões | OK | Atualizar com os resultados da Fase 3 |
| I. Revisão bibliográfica e estado da arte | FALTA | Só há 6 referências e nenhuma secção de estado da arte. Ver `BIBLIOGRAFIA_SUGERIDA.md` |
| I. Relação com os conteúdos programáticos | OK | |
| I. Comparação crítica das abordagens existentes | FALTA | RAG vs LLM sem RAG vs pesquisa lexical vs ajuste fino |
| I. Requisitos de IA responsável | PARCIAL | Um parágrafo no relatório; usar `IA_RESPONSAVEL.md` |
| II. Caso de uso, requisitos, corpus, prompts, ferramentas | OK | |
| II. Metodologia, de preferência CRISP-DM | PARCIAL | Acrescentar a tabela de correspondência abaixo |
| II. Arquitetura e fluxo | OK | Acrescentar BM25/híbrido e interface |
| II. Implementação em Python, documentada | OK | |
| II. Baseline vs alternativas, métricas, afinação | PARCIAL | Recuperação completa; geração só numa amostra; baseline sem RAG e juiz por correr. Validação cruzada não se aplica (sem treino): justificar |
| II. Resultados, análise de erros, explicabilidade, limitações, trabalho futuro | PARCIAL | Dados existem; falta escrever no relatório |

### CRISP-DM aplicado ao projeto
| Fase | No projeto |
|---|---|
| Compreensão do problema | Consulta de regulamentos dispersos; risco de alucinação; questões QI 1 a 3 |
| Compreensão dos dados | 4 PDFs, 3 digitalizados; discrepância entre página impressa e física |
| Preparação | OCR, limpeza de cabeçalhos, chunking, metadados de documento e página |
| Modelação | Embeddings multilingues, ChromaDB, BM25 e híbrido, prompt com recusa e citação |
| Avaliação | Benchmark de 50 perguntas; recuperação, geração e factualidade; análise de erros |
| Disponibilização | Interface Streamlit, README, testes, plano de atualização do corpus |

## Critérios de avaliação
| Critério (peso) | Estado | Principal lacuna |
|---|---|---|
| Enquadramento e alinhamento (10%) | OK | |
| Bibliografia e estado da arte (10%) | FALTA | Secção de revisão e comparação crítica; alargar referências |
| Metodologia, dados, arquitetura, planeamento (10%) | PARCIAL | CRISP-DM; atualizar a Tabela 3 do relatório |
| Código Python e qualidade técnica (25%) | OK | Rever o histórico do git por causa da chave |
| Experimentação e comparação (15%) | PARCIAL | Avaliação completa de geração, baseline sem RAG, repetições |
| Análise crítica e IA responsável (10%) | PARCIAL | Escrever no relatório (AI Act, RGPD) |
| Relatório e reprodutibilidade (5%) | PARCIAL | Relatório final por escrever; README OK |
| Apresentações intermédias e resposta ao feedback (5%) | PARCIAL | Mostrar explicitamente como respondeste ao feedback das sessões 1 e 2 |
| Apresentação final, demonstração e defesa (10%) | A fazer | Ensaiar a demonstração; ter cópia dos resultados se a API falhar |

## Incoerências entre fases a corrigir no relatório final
1. Resumo e tabelas ainda usam o benchmark de 12 perguntas e a conclusão de que `top_k=3` chega. Com 36 positivas, k=5 sobe a página de 80,6% para 94,4%.
2. A escolha de 800/100 baseou-se em 9 perguntas. Com 36, 500/50 e 800/100 diferem em 2 perguntas (k=3).
3. A interface está descrita como "prevista"; já existe.
4. A Tabela 3 (cronograma) indica a Fase 2 a 30/11; a proposta marca a 2.ª sessão a 25/11.
5. A QI 3 afirma 100% de recusas corretas; com os novos testes, a recusa estrita das injeções é 1/3 (3/3 com recusa ampla).
