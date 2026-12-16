"""interface Streamlit do assistente RAG dos regulamentos do ISLA Gaia.
execução: streamlit run src/app.py"""
import time
import streamlit as st

from config import GROQ_MODEL, TEMPERATURA, TOP_K
from generator import generate_answer_with_stats
from retriever import MODOS, search_relevant_chunks

# página e aviso permanente de que é um protótipo e de que a pergunta é enviada a um serviço externo
st.set_page_config(page_title="Assistente de Regulamentos ISLA-Gaia", page_icon="📚", layout="wide")
st.title("📚 Assistente de Regulamentos do ISLA-Gaia")
st.warning(
    "Protótipo académico, **não oficial**. Responde apenas com base em 4 regulamentos e pode errar. "
    "Confirma sempre nas fontes citadas. **Não escrevas dados pessoais**: a pergunta e os excertos são enviados "
    f"a um serviço externo (Groq, modelo {GROQ_MODEL}).",
    icon="⚠️",
)

# barra lateral com os parâmetros que o utilizador pode alterar
with st.sidebar:
    st.header("Parâmetros")
    top_k = st.slider("Excertos recuperados (top_k)", 1, 8, TOP_K)
    modo = st.selectbox("Estratégia de recuperação", MODOS, index=0, help="denso = embeddings; bm25 = lexical; hibrido = fusão RRF")
    temperatura = st.slider("Temperatura", 0.0, 1.0, TEMPERATURA, 0.05)
    st.caption("Valores por defeito = configuração avaliada no relatório.")

# perguntas de exemplo para o utilizador experimentar
EXEMPLOS = [
    "Qual é o e-mail da Comissão de Ética?",
    "Quantos créditos são precisos para o estatuto de estudante atleta?",
    "Posso comer nos laboratórios de informática?",
    "Qual é o valor da propina mensal?",
]
st.caption("Exemplos: " + " · ".join(EXEMPLOS))
pergunta = st.text_input("Faz a tua pergunta sobre os regulamentos:", max_chars=500)

# só responde quando há uma pergunta escrita
if pergunta.strip():
    try:
        # primeiro recupera os blocos e depois gera a resposta, medindo o tempo de cada fase
        t0 = time.perf_counter()
        chunks = search_relevant_chunks(pergunta, top_k=top_k, modo=modo)
        t_rec = time.perf_counter() - t0
        with st.spinner("A gerar a resposta..."):
            resposta, espera = generate_answer_with_stats(pergunta, chunks, temperatura)
        t_total = time.perf_counter() - t0 - espera
    except Exception as e:  # falta a chave, o índice não foi criado ou a rede falhou
        st.error(f"Não foi possível responder: {e}")
        st.stop()

    st.subheader("Resposta")
    st.markdown(resposta)
    st.caption(f"Recuperação: {t_rec:.2f}s · total (sem esperas de rate limit): {t_total:.2f}s")

    # mostra os blocos usados, para o utilizador poder verificar a resposta
    st.subheader("Fontes consultadas (explicabilidade)")
    for i, c in enumerate(chunks, start=1):
        dist = f" · distância cosseno {c['distancia']:.3f}" if c.get("distancia") is not None else ""
        with st.expander(f"[{i}] {c['documento']} — página {c['pagina']}{dist}"):
            st.write(c["text"])
    st.info("Supervisão humana: valida a resposta no excerto citado antes de agir com base nela.")
