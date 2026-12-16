---
Documento de trabalho para a secção "Análise crítica e IA responsável" do relatório. Não é aconselhamento jurídico:
confirmar os artigos e as datas de aplicação na versão em vigor (EUR-Lex) antes de citar.
---
# IA responsável: análise do assistente RAG de regulamentos

| Dimensão | Risco concreto neste projeto | Medida implementada ou a implementar |
|---|---|---|
| Explicabilidade | O utilizador não vê porque a resposta foi dada | A interface mostra os excertos, documento, página e distância de cada fonte; a resposta cita documento e página |
| Factualidade | Alucinação ou resposta com base em conhecimento externo | Prompt restritivo com recusa padrão; avaliação de recusas em perguntas fora do corpus e próximas do tema; fidelidade por factos obrigatórios e juiz LLM |
| Cibersegurança | Prompt injection pela pergunta ou por texto dos PDFs; fuga da chave da API | Regra 4 do prompt (pergunta e contexto são dados); 3 perguntas de injeção no benchmark; chave só em `.env` (ignorado pelo git) e `.env.example` sem segredos |
| Privacidade (RGPD, Reg. UE 2016/679) | As perguntas e os excertos vão para a Groq (fornecedor externo, possivelmente fora do EEE) e podem conter dados pessoais | O corpus não tem dados pessoais; aviso na interface para não escrever dados pessoais; não se guardam perguntas; para uso real: contrato de subcontratação (art. 28.º), verificar localização e garantias de transferência (cap. V), ou usar modelo local |
| Enviesamento | Corpus só em português, 4 documentos, tom institucional; embeddings multilingues treinados sobretudo em inglês | Medir por categoria de pergunta; documentar o âmbito; o assistente recusa o que o corpus não cobre |
| Propriedade intelectual | Os regulamentos são documentos institucionais do ISLA; modelos e bibliotecas têm licenças próprias | Confirmar autorização do ISLA para redistribuir os PDFs no repositório; listar licenças (MiniLM, ChromaDB, Streamlit, Groq/gpt-oss) |
| Supervisão humana | Uma resposta errada pode levar o estudante a decidir mal (por exemplo, prazos) | A interface avisa para validar no excerto; sistema consultivo, nunca decisório; a fonte oficial prevalece |
| Conformidade jurídica (AI Act, Reg. UE 2024/1689) | Classificação de risco e transparência | Ver abaixo |

## AI Act: enquadramento a confirmar
- O sistema responde a perguntas sobre regulamentos. Não decide admissões, não avalia resultados de aprendizagem nem monitoriza provas,
  que são os usos de educação listados no Anexo III. A classificação provável é **risco limitado**, mas deve ser justificada no relatório.
- Obrigação de transparência (art. 50.º): informar que o utilizador interage com um sistema de IA. A interface tem esse aviso.
- As obrigações de modelos de IA de uso geral recaem sobre o fornecedor do modelo, não sobre este projeto.
- Se o uso evoluísse para apoiar decisões sobre estudantes (ex.: atribuir estatutos), a classificação teria de ser reavaliada.

## Limitações a declarar
Benchmark pequeno e escrito por quem conhece o corpus; OCR com erros não quantificados até correr `src/ocr_quality.py`; LLM não determinista;
dependência de serviço externo; documentos podem ficar desatualizados (não há plano de atualização automático: reindexar com `vectorstore.py`).

## Plano de atualização
Quando um regulamento mudar: substituir o PDF em `data/raw/`, apagar `data/processed/pages.json`, voltar a correr o OCR e `vectorstore.py`,
e repetir `evaluate.py`; registar a versão do corpus e do modelo nos resultados.
