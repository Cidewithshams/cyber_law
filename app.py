import streamlit as st, fitz, requests, os, re
from bs4 import BeautifulSoup
import numpy as np
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

# ========= ADVANCED RAG CONFIG =========
CHUNK_SIZE = 800
CHUNK_OVERLAP = 150
TOP_K_RETRIEVE = 20
TOP_K_RERANK = 5

@st.cache_resource
def load_models():
    embed_model = SentenceTransformer('all-MiniLM-L6-v2') # Embedding model
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2') # Reranker
    return embed_model, reranker

embed_model, reranker = load_models()
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

def advanced_split(text):
    # Overlap chunking - Advanced technique
    chunks = []
    start = 0
    while start < len(text):
        end = start + CHUNK_SIZE
        chunks.append(text[start:end])
        start += CHUNK_SIZE - CHUNK_OVERLAP
    return chunks

@st.cache_resource
def build_advanced_kb():
    # Your same PDF loading logic
    docs, srcs = [], []
    # ... (yahan tumhara purana build_kb wala code rahega, pdf + website se text)
    # For demo, reading from links file
    with open("cyber_law_links.txt") as f:
        for line in f:
            url = line.strip()
            if not url: continue
            try:
                if url.endswith(".pdf"):
                    r = requests.get(url); doc = fitz.open(stream=r.content, filetype="pdf")
                    txt = "".join([p.get_text() for p in doc])
                else:
                    html = requests.get(url, timeout=10).text
                    txt = BeautifulSoup(html, 'html.parser').get_text()
                for ch in advanced_split(txt):
                    docs.append(ch); srcs.append(url)
            except: continue
    
    # FAISS Vector DB - Yehi Advanced RAG ki jaan hai
    embeddings = embed_model.encode(docs, show_progress_bar=True)
    dim = embeddings.shape[1]
    index = faiss.IndexFlatL2(dim)
    index.add(np.array(embeddings).astype('float32'))
    return docs, srcs, index

def advanced_retrieve(question, docs, index):
    # Step 1: Hybrid - Vector Search (20 chunks)
    q_emb = embed_model.encode([question])
    D, I = index.search(np.array(q_emb).astype('float32'), TOP_K_RETRIEVE)
    candidates = [docs[i] for i in I[0]]
    
    # Step 2: Reranking - Cross Encoder se best 5 nikalo (Advanced)
    pairs = [[question, c] for c in candidates]
    scores = reranker.predict(pairs)
    ranked = sorted(zip(candidates, scores), key=lambda x: x[1], reverse=True)
    return [r[0] for r in ranked[:TOP_K_RERANK]]

# LLM Generation same as before
def gen_ans(q, ctx):
    prompt = f"You are Pakistan Cyber Law Expert. Answer ONLY from Context. Cite PECA Section.\n\nContext:\n{ctx}\n\nQuestion: {q}\n\nAnswer with Section + Punishment + Helpline 1799:"
    res = client.chat.completions.create(
        model="openai/gpt-oss-20b",
        messages=[{"role":"user","content":prompt}]
    )
    return res.choices[0].message.content

# Streamlit UI (tumhara purana UI same rahega)
st.title("CYBER LAW - Advanced RAG")
docs, srcs, index = build_advanced_kb()
q = st.chat_input("PECA Section?")
if q:
    ctx_chunks = advanced_retrieve(q, docs, index)
    ctx = "\n\n".join(ctx_chunks)
    ans = gen_ans(q, ctx)
    st.write(ans)
