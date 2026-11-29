import streamlit as st
import requests
import fitz
from bs4 import BeautifulSoup
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CYBER LAW AI", page_icon="⚖️", layout="wide")
st.title("⚖️ CYBER LAW AI - Pakistan")
st.caption("NCCIA Official | PECA 2016 | Helpline 1799")

# Groq client
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except:
    st.error("GROQ_API_KEY not found in Secrets!")
    st.stop()

def split_text(text, size=700, overlap=100):
    chunks = []
    start = 0
    while start < len(text):
        chunks.append(text[start:start+size])
        start += size - overlap
    return chunks

@st.cache_resource
def load_kb():
    docs = []
    urls = []
    try:
        with open("cyber_law_links.txt", "r") as f:
            links = [l.strip() for l in f if l.strip()]
    except:
        links = []
    
    for url in links:
        try:
            if url.endswith(".pdf"):
                r = requests.get(url, timeout=20)
                doc = fitz.open(stream=r.content, filetype="pdf")
                txt = "".join([p.get_text() for p in doc])
            else:
                r = requests.get(url, timeout=15, headers={"User-Agent": "Mozilla/5.0"})
                txt = BeautifulSoup(r.text, "html.parser").get_text(" ")
            for ch in split_text(txt):
                if len(ch) > 150:
                    docs.append(ch)
                    urls.append(url)
        except:
            continue
    
    if len(docs) == 0:
        docs = [
            "PECA Section 3 Unauthorized Access - 6 months jail. Complaint at complaint.nccia.gov.pk",
            "PECA Section 20 Dignity - 3 years jail for blackmailing",
            "PECA Section 21 Modesty - 5 years jail",
            "PECA 26A Fake News - 3 years jail - NCCIA",
            "NCCIA Helpline 1799 - New cybercrime agency Pakistan"
        ]
        urls = ["https://nccia.gov.pk"] * 5
    
    vectorizer = TfidfVectorizer(stop_words="english")
    matrix = vectorizer.fit_transform(docs)
    return docs, urls, vectorizer, matrix

def retrieve(query, docs, vectorizer, matrix):
    q_vec = vectorizer.transform([query])
    scores = cosine_similarity(q_vec, matrix).flatten()
    top = scores.argsort()[::-1][:5]
    return [docs[i] for i in top]

def get_answer(q, context):
    prompt = f"You are Pakistan Cyber Law Expert. Answer from context only. Always mention PECA Section, punishment, NCCIA portal complaint.nccia.gov.pk, Helpline 1799.\n\nContext:\n{context}\n\nQuestion: {q}"
    res = client.chat.completions.create(
        model="llama-3.3-70b-versatile",
        messages=[{"role": "user", "content": prompt}]
    )
    return res.choices[0].message.content

docs, srcs, vectorizer, matrix = load_kb()
st.success(f"Loaded {len(docs)} legal chunks")

# Session
if "messages" not in st.session_state:
    st.session_state["messages"] = []

# Chips
c1, c2, c3, c4 = st.columns(4)
if c1.button("Hacking?"):
    st.session_state["temp_q"] = "Hacking punishment PECA?"
if c2.button("PECA 26A?"):
    st.session_state["temp_q"] = "What is PECA 26A?"
if c3.button("FB Hacked"):
    st.session_state["temp_q"] = "My Facebook hacked"
if c4.button("NCCIA?"):
    st.session_state["temp_q"] = "How to file NCCIA complaint?"

for msg in st.session_state["messages"]:
    with st.chat_message(msg["role"]):
        st.write(msg["content"])

user_q = st.chat_input("Apna sawal likhein...")
final_q = st.session_state.pop("temp_q", None) or user_q

if final_q:
    st.session_state["messages"].append({"role": "user", "content": final_q})
    with st.chat_message("user"):
        st.write(final_q)
    with st.chat_message("assistant"):
        with st.spinner("Searching PECA Act..."):
            ctx = retrieve(final_q, docs, vectorizer, matrix)
            ans = get_answer(final_q, "\n".join(ctx))
            st.write(ans)
            with st.expander("Sources"):
                for s in set(srcs[:3]):
                    st.write(s)
    st.session_state["messages"].append({"role": "assistant", "content": ans})
