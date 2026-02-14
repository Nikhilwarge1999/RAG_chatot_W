import os
import faiss
import numpy as np
from groq import Groq
from dotenv import load_dotenv
from sentence_transformers import SentenceTransformer
from pypdf import PdfReader

load_dotenv()

client = Groq(api_key=os.getenv("GROQ_API_KEY"))
embed_model = SentenceTransformer("all-MiniLM-L6-v2")

MODEL = "llama-3.3-70b-versatile"


# ---------- PDF TEXT ----------
def read_pdf(file):
    reader = PdfReader(file)
    return "\n".join(page.extract_text() for page in reader.pages if page.extract_text())


# ---------- CHUNKING ----------
def chunk_text(text, size, overlap):
    chunks = []
    start = 0
    while start < len(text):
        end = start + size
        chunks.append(text[start:end])
        start += size - overlap
    return chunks


# ---------- VECTOR STORE ----------
def create_vectorstore(chunks):
    embeddings = embed_model.encode(chunks)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings))
    return index, embeddings


# ---------- RETRIEVAL ----------
def retrieve(query, chunks, index, embeddings, k=3):
    q_embed = embed_model.encode([query])
    _, idx = index.search(np.array(q_embed), k)
    return [chunks[i] for i in idx[0]]


# ---------- LLM RESPONSE ----------
def generate_answer(query, context, temp, max_tokens):

    prompt = f"""
Answer question using ONLY context below.
If answer not in context, say "Not found in document".

Context:
{context}

Question:
{query}
"""

    res = client.chat.completions.create(
        model=MODEL,
        messages=[{"role":"user","content":prompt}],
        temperature=temp,
        max_tokens=max_tokens
    )

    return res.choices[0].message.content