"""interface Streamlit do assistente RAG dos regulamentos do ISLA Gaia.
execução: streamlit run src/app.py"""
import time
import streamlit as st

from config import GROQ_MODEL, TEMPERATURA, TOP_K
from generator import generate_answer_with_stats
from retriever import MODOS, search_relevant_chunks

# perguntas de exemplo, com o texto curto do botão e a pergunta que vai para a caixa de pesquisa
EXEMPLOS = {
    "Contacto da Comissão de Ética": "Qual é o endereço de e-mail para contactar a Comissão de Ética do ISLA?",
    "Exames do estudante atleta": "Quantos exames anuais pode o estudante atleta requerer em época especial?",
    "Alterações ao horário dos laboratórios": "Com que antecedência mínima deve ser anunciada qualquer alteração ao horário dos laboratórios e do Centro de Informática?",
    "Valor da propina mensal": "Qual é o valor da propina mensal da Licenciatura em Engenharia Informática no ISLA-Gaia?",
}
# nomes dos modos de recuperação, como aparecem na lista
NOMES_MODOS = {"denso": "Por significado (denso)", "bm25": "Por palavras (BM25)", "hibrido": "Os dois combinados (híbrido)"}

# nomes dos documentos com acentos, para mostrar ao utilizador
NOMES_DOCUMENTOS = {
    "Codigo_de_Conduta_e_Etica.pdf": "Código de Conduta e Ética",
    "Regulamento_Estudante_Atleta.pdf": "Estatuto do Estudante Atleta",
    "Regulamento_Centro_Informatica.pdf": "Regulamento do Centro de Informática",
    "Avaliacao_Estudantes_Invisuais.pdf": "Avaliação de Estudantes Invisuais",
}


def escolher_exemplo(texto):
    """coloca o exemplo na caixa de pesquisa, e o utilizador é que carrega em Pesquisar."""
    st.session_state["pergunta"] = texto


st.set_page_config(page_title="Assistente de Regulamentos do ISLA Gaia", layout="centered")
st.title("Assistente de Regulamentos")
st.write("Pesquisa em quatro regulamentos do ISLA Gaia, com indicação do documento e da página.")

# barra lateral com os parâmetros que o utilizador pode alterar
with st.sidebar:
    st.header("Opções de pesquisa")
    top_k = st.slider("Número de excertos", 1, 8, TOP_K)
    modo = st.selectbox("Tipo de pesquisa", MODOS, index=0, format_func=NOMES_MODOS.get)
    temperatura = st.slider("Temperatura do modelo", 0.0, 1.0, TEMPERATURA, 0.05,
                            help="Com valores baixos, as respostas variam menos.")
    st.caption("Os valores iniciais são os que foram avaliados no relatório.")

# caixa de pesquisa, que responde com o botão ou com a tecla Enter
with st.form("pesquisa", border=False):
    pergunta = st.text_input("Escreve a tua pergunta", key="pergunta", max_chars=500,
                             placeholder="Exemplo: quem decide os casos omissos no regulamento do Centro de Informática?")
    pesquisar = st.form_submit_button("Pesquisar", type="primary")

# aviso permanente de que é um protótipo com IA e de que a pergunta é enviada a um serviço externo
st.caption(
    "Protótipo académico não oficial, que usa inteligência artificial e pode errar. Confirma sempre a resposta nas fontes. "
    f"**Não escrevas dados pessoais**, porque a pergunta e os excertos são enviados a um serviço externo (Groq, modelo {GROQ_MODEL})."
)

# os exemplos ficam sempre visíveis, para se poder fazer outra pergunta sem recarregar a página
st.markdown("**Exemplos** (clica num para o colocar na caixa de pesquisa)")
colunas = st.columns(2)
for i, (titulo, exemplo) in enumerate(EXEMPLOS.items()):
    colunas[i % 2].button(titulo, key=f"exemplo_{i}", on_click=escolher_exemplo, args=(exemplo,))

# só pesquisa quando o utilizador carrega em Pesquisar ou na tecla Enter
if pesquisar:
    # apaga a resposta anterior, para não ficar à vista se a nova pesquisa falhar
    st.session_state.pop("resultado", None)
    if not pergunta.strip():
        st.warning("Escreve uma pergunta ou escolhe um dos exemplos.")
        st.stop()
    try:
        # primeiro recupera os blocos e depois gera a resposta, medindo o tempo de cada fase
        t0 = time.perf_counter()
        with st.spinner("A pesquisar nos regulamentos..."):
            chunks = search_relevant_chunks(pergunta, top_k=top_k, modo=modo)
            t_rec = time.perf_counter() - t0
            resposta, espera = generate_answer_with_stats(pergunta, chunks, temperatura)
        t_total = time.perf_counter() - t0 - espera
    except Exception as e:  # falta a chave, o índice não foi criado ou a rede falhou
        st.error(f"Não foi possível responder: {e}")
        st.stop()
    # guarda o resultado, porque o Streamlit volta a correr o ficheiro a cada clique
    st.session_state["resultado"] = {"pergunta": pergunta, "resposta": resposta, "chunks": chunks,
                                     "t_rec": t_rec, "t_total": t_total}

# sem nenhuma pesquisa feita, não há mais nada para mostrar
if "resultado" not in st.session_state:
    st.stop()
resultado = st.session_state["resultado"]

st.subheader("Resposta")
# mostra a pergunta respondida, porque a caixa de pesquisa já pode ter outra
st.markdown("**Pergunta:**")
st.text(resultado["pergunta"])
with st.container(border=True):
    st.markdown(resultado["resposta"])
st.caption(f"Pesquisa em {resultado['t_rec']:.2f} s, resposta completa em {resultado['t_total']:.2f} s".replace(".", ","))

# mostra os blocos usados, para o utilizador poder verificar a resposta
st.subheader("Fontes consultadas")
st.write("Confirma a resposta nestes excertos antes de a usares. O texto oficial prevalece sempre.")
for i, c in enumerate(resultado["chunks"], start=1):
    nome = NOMES_DOCUMENTOS.get(c["documento"], c["documento"])
    with st.expander(f"{i}. {nome}, página {c['pagina']}"):
        st.write(c["text"])
        if c.get("distancia") is not None:
            st.caption(f"Distância do cosseno: {c['distancia']:.3f}. Quanto menor, mais próximo da pergunta.".replace("0.", "0,", 1))
