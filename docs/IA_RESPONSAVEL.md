# IA responsável no assistente RAG de regulamentos

Esta análise acompanha a secção "Limitações e IA Responsável" do relatório.

| Dimensão | Risco neste projeto | Medida adotada |
|---|---|---|
| Explicabilidade | O utilizador não percebe de onde vem a resposta | A resposta cita documento e página, e a interface mostra os excertos usados e a distância de cada um |
| Factualidade | Resposta inventada ou baseada em conhecimento externo | Prompt restritivo com recusa padrão, 14 perguntas negativas no benchmark e verificação dos factos obrigatórios |
| Cibersegurança | Injeção de prompt e fuga da chave da API | O prompt trata a pergunta e o contexto como dados, há 3 perguntas de injeção no benchmark e a chave fica só no ficheiro `.env`, ignorado pelo git |
| Privacidade | As perguntas e os excertos são enviados à Groq, um serviço externo | O corpus não tem dados pessoais de estudantes, as perguntas não são guardadas e a interface pede para não escrever dados pessoais |
| Enviesamento | Corpus pequeno e só em português, benchmark alargado com apoio de IA e sem revisão manual das respostas esperadas, embeddings com desempenho diferente conforme a formulação da pergunta | Resultados apresentados por categoria de pergunta, com a paráfrase identificada como a mais fraca |
| Propriedade intelectual | Os regulamentos pertencem ao ISLA | Uso apenas académico. A redistribuição dos PDFs depende de autorização da instituição e a licença do repositório cobre só o código |
| Supervisão humana | Uma resposta errada pode levar a uma má decisão | A interface pede para confirmar no excerto citado. O texto oficial prevalece sempre |
| Conformidade jurídica | Transparência e proteção de dados | Ver a secção seguinte |

## Enquadramento jurídico

O sistema apoia a consulta de regulamentos. Não decide admissões, não avalia estudantes e não vigia provas, que são os usos na educação listados no Anexo III do Regulamento (UE) 2024/1689. O dever relevante é o de transparência (artigo 50.º), cumprido com o aviso na interface.

Se o sistema passasse a apoiar decisões sobre estudantes, como a atribuição de estatutos, esta classificação teria de ser revista.

Num uso real seria ainda necessário um contrato de subcontratação com o fornecedor (artigo 28.º do Regulamento (UE) 2016/679) e garantias para a transferência de dados para fora da União Europeia (capítulo V), ou então um modelo local.

## Limitações

O benchmark é pequeno. A qualidade do OCR foi medida em três páginas (CER médio de 2,0% e WER médio de 6,2%), face a transcrições feitas por um modelo de IA e sem revisão humana. O modelo de linguagem não é determinista e depende de um serviço externo.

## Atualização do corpus

1. Substituir o PDF em `data/raw/` e apagar `data/processed/pages.json`.
2. Repetir o OCR e criar o índice com `python src/vectorstore.py`.
3. Repetir a avaliação com `python src/evaluate.py` e registar a versão do corpus e do modelo.
