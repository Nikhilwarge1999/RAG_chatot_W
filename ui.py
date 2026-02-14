import streamlit as st
from backend import read_pdf, chunk_text, create_vectorstore, retrieve, generate_answer

st.set_page_config(page_title="PDF RAG Chatbot", page_icon="📄")
st.title("📄 Chat With Your PDF")

# -------- Sidebar Controls --------
st.sidebar.header("⚙️ Settings")

chunk_size = st.sidebar.slider("Chunk Size", 200, 2000, 800)
overlap = st.sidebar.slider("Chunk Overlap", 0, 500, 100)
temperature = st.sidebar.slider("Temperature", 0.0, 1.0, 0.7)
max_tokens = st.sidebar.slider("Max Tokens", 100, 2000, 1024)

# -------- File Upload --------
uploaded = st.file_uploader("Upload PDF", type="pdf")

if uploaded:

    if "vector_ready" not in st.session_state:
        text = read_pdf(uploaded)
        chunks = chunk_text(text, chunk_size, overlap)
        index, embeds = create_vectorstore(chunks)

        st.session_state.chunks = chunks
        st.session_state.index = index
        st.session_state.embeds = embeds
        st.session_state.vector_ready = True

        st.success("PDF processed successfully!")

# -------- Chat --------
if "history" not in st.session_state:
    st.session_state.history = []

for role, msg in st.session_state.history:
    st.chat_message(role).write(msg)

query = st.chat_input("Ask question from PDF")

if query:
    st.chat_message("user").write(query)
    st.session_state.history.append(("user", query))

    with st.spinner("Thinking..."):
        context_chunks = retrieve(
            query,
            st.session_state.chunks,
            st.session_state.index,
            st.session_state.embeds
        )

        context = "\n".join(context_chunks)

        answer = generate_answer(query, context, temperature, max_tokens)

    st.chat_message("assistant").write(answer)
    st.session_state.history.append(("assistant", answer))