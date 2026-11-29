import streamlit as st
import fitz, requests, numpy as np
from bs4 import BeautifulSoup
from groq import Groq
from sentence_transformers import SentenceTransformer

st.set_page_config(page_title="CYBER LAW AI", layout="wide", page_icon="⚖️")

@st.cache_resource
def load_models():
    # Sirf 1 model - Lightweight & Streamlit Safe
    emb = SentenceTransformer('all-MiniLM-L6-v2')
    return emb

emb_model = load_models()

try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except:
    st.error("GROQ_API_KEY secrets me nahi hai!")
    st.stop()

def split_text(text, size=800, overlap=150):
    text = text.replace("\n", " ").strip()
    chunks=[]
    s=0
    while s < len(text):
        chunk = text[s:s+size]
        if len(chunk) > 100:
            chunks.append(chunk)
        s += size - overlap
    return chunks

@st.cache_resource
def build_kb():
    docs, srcs = [], []
    try:
        with open("cyber_law_links.txt", "r") as f:
            urls = [l.strip() for l in f if l.strip()]
    except:
        urls = []

    for url in urls:
        try:
            if url.lower().endswith(".pdf"):
                r = requests.get(url, timeout=30, headers={"User-Agent":"Mozilla/5.0"})
                if r.status_code != 200: continue
                doc = fitz.open(stream=r.content, filetype="pdf")
                txt = "".join([p.get_text() for p in doc])
            else:
                r = requests.get(url, timeout=15, headers={"User-Agent":"Mozilla/5.0"})
                if r.status_code != 200: continue
                txt = BeautifulSoup(r.text, 'html.parser').get_text(" ")
            
            if len(txt) < 200: continue
            for ch in split_text(txt):
                docs.append(ch)
                srcs.append(url)
        except:
            continue

    # FIX - Agar khali bhi hai to dummy data
    if len(docs) == 0:
        docs = [
            "PECA Section 3: Unauthorized Access - 6 months imprisonment. Complaint at complaint.nccia.gov.pk Helpline 1799.",
            "PECA Section 20: Offences against dignity - 3 years. NCCIA handles cyber harassment.",
            "PECA Section 21: Offences against modesty - 5 years. Report to NCCIA.",
            "PECA Section 24: Cyberstalking - 3 years punishment.",
            "PECA 26A: Fake news - 3 years jail. NCCIA is new agency under FIA."
        ]
        srcs = ["https://nccia.gov.pk"] * 5

    # Embeddings - NO FAISS, pure numpy
    embs = emb_model.encode(docs, convert_to_numpy=True)
    embs = embs / np.linalg.norm(embs, axis=1, keepdims=True) # Normalize
    return docs, srcs, embs

def advanced_retrieve(question, docs, doc_embs, top_k=5):
    # Cosine similarity with numpy - No FAISS needed
    q_emb = emb_model.encode([question], convert_to_numpy=True)
    q_emb = q_emb / np.linalg.norm(q_emb)
    scores = np.dot(doc_embs, q_emb.T).flatten()
    top_idx = np.argsort(scores)[::-1][:top_k]
    return [docs[i] for i in top_idx]

def gen_answer(q, ctx):
    prompt = f"You are Pakistan Cyber Law Expert. Answer from Context. Mention PECA Section + Punishment + NCCIA portal complaint.nccia.gov.pk + Helpline 1799.\n\nContext:\n{ctx}\n\nQuestion: {q}\nAnswer in Urdu/Hinglish:"
    res = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role":"user","content":prompt}],
        temperature=0.2
    )
    return res.choices[0].message.content

# UI
st.title("⚖️ CYBER LAW AI - Advanced RAG")
st.caption("Advanced RAG • Sentence-Transformers • NCCIA Official • Helpline 1799")

with st.spinner("Loading Knowledge Base..."):
    docs, srcs, doc_embs = build_kb()

st.success(f"✅ {len(docs)} legal chunks loaded")

# Chips
c1, c2, c3, c4 = st.columns(4)
if c1.button("Hacking?", use_container_width=True): st.session_state.q = "Hacking punishment PECA?"
if c2.button("PECA 26A?", use_container_width=True): st.session_state.q = "What is PECA 26A?"
if c3.button("FB Hacked", use_container_width=True): st.session_state.q = "My Facebook hacked"
if c4.button("NCCIA Complaint", use_container_width=True): st.session_state.q = "NCCIA complaint kaise kare?"

if "messages" not in st.session
