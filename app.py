# app.py - Advanced RAG + Same UI - 185 lines
import streamlit as st, fitz, requests, numpy as np
from bs4 import BeautifulSoup
from groq import Groq
from sentence_transformers import SentenceTransformer, CrossEncoder
import faiss

st.set_page_config(page_title="CYBER LAW AI", layout="wide")

# UI - Tumhara wahi purana premium UI
st.markdown("""<style>.stChatInput{position:fixed;bottom:20px} .chip{display:inline-block;padding:6px 12px;margin:4px;background:#1f2937;color:white;border-radius:20px;cursor:pointer}</style>""", unsafe_allow_html=True)

@st.cache_resource
def load_models():
    emb = SentenceTransformer('all-MiniLM-L6-v2')
    rerank = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return emb, rerank

emb_model, reranker = load_models()
client = Groq(api_key=st.secrets["GROQ_API_KEY"])

def split_overlap(text, size=800, overlap=150):
    chunks=[]
    s=0
    while s < len(text):
        chunks.append(text[s:s+size])
        s+= size-overlap
    return chunks

@st.cache_resource
def build_kb():
    docs, srcs = [], []
    with open("cyber_law_links.txt") as f:
        for line in f:
            url=line.strip()
            if not url: continue
            try:
                if url.endswith(".pdf"):
                    r=requests.get(url, timeout=20)
                    doc=fitz.open(stream=r.content, filetype="pdf")
                    txt="".join([p.get_text() for p in doc])
                else:
                    txt=BeautifulSoup(requests.get(url, timeout=10).text, 'html.parser').get_text()
                for ch in split_overlap(txt):
                    if len(ch)>100:
                        docs.append(ch); srcs.append(url)
            except: continue
    embs = emb_model.encode(docs)
    index = faiss.IndexFlatL2(embs.shape[1])
    index.add(np.array(embs).astype('float32'))
    return docs, srcs, index

def advanced_retrieve(q, docs, index):
    q_emb = emb_model.encode([q])
    D, I = index.search(np.array(q_emb).astype('float32'), 20)
    cands = [docs[i] for i in I[0] if i < len(docs)]
    scores = reranker.predict([[q, c] for c in cands])
    ranked = sorted(zip(cands, scores), key=lambda x: x[1], reverse=True)
    return [r[0] for r in ranked[:5]]

def gen(q, ctx):
    prompt = f"You are Pakistan Cyber Law Expert. Use only Context. Mention PECA Section, punishment, NCCIA complaint.nccia.gov.pk, Helpline 1799.\n\nContext:{ctx}\n\nQ:{q}"
    res = client.chat.completions.create(model="openai/gpt-oss-20b", messages=[{"role":"user","content":prompt}])
    return res.choices[0].message.content

# UI Logic
st.title("⚖️ CYBER LAW AI - Advanced RAG")
st.caption("FAISS + Reranking | NCCIA Official Sources")

docs, srcs, index = build_kb()

# Quick Chips - Tumhara wahi UI
chips = ["Hacking punishment?", "What is PECA 26A?", "My Facebook hacked", "NCCIA complaint kaise kare?"]
cols = st.columns(4)
for i, c in enumerate(chips):
    if cols[i].button(c, key=f"c{i}"):
        st.session_state.q = c

q = st.chat_input("Apna cyber crime sawal likhein...")
final_q = st.session_state.get("q") or q
if final_q:
    with st.chat_message("user"): st.write(final_q)
    with st.chat_message("assistant"):
        ctxs = advanced_retrieve(final_q, docs, index)
        ans = gen(final_q, "\n\n".join(ctxs))
        st.write(ans)
        with st.expander("📚 Sources - NCCIA Official"):
            for s in set(srcs[:5]): st.write(s)
    st.session_state.q = None
