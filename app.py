import streamlit as st
import requests, fitz
from bs4 import BeautifulSoup
from groq import Groq
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="CYBER LAW AI - Pakistan", page_icon="⚖️", layout="wide")

# --- PREMIUM UI CSS ---
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;600;800&display=swap');
.stApp { background: #0B1220; font-family: 'Inter', sans-serif; }
header, footer {visibility: hidden;}
.top-nav { display:flex; justify-content:space-between; align-items:center; padding:12px 0; border-bottom:1px solid #1E293B; }
.logo { font-weight:800; font-size:22px; color:white; }
.badge { background:#132A2A; color:#34D399; border:1px solid #1E4D4D; padding:6px 12px; border-radius:20px; font-size:12px; }
.helpline { background:#22C55E; color:black; padding:8px 16px; border-radius:20px; font-weight:600; font-size:13px; }
.hero { padding: 40px 0 20px 0; }
.hero h1 { font-size: 42px; font-weight:800; color:white; line-height:1.1; }
.hero h1 span { color:#4F7CFF; }
.hero p { color:#94A3B8; font-size:16px; margin-top:12px; max-width:500px; }
.stat-card { background: rgba(255,255,255,0.04); border:1px solid rgba(255,255,255,0.08); border-radius:16px; padding:16px; backdrop-filter: blur(10px); }
.chat-card { background: rgba(255,255,255,0.06); border:1px solid rgba(255,255,255,0.1); border-radius:24px; padding:24px; margin-top:20px; }
.stChatInput { border-radius: 24px !important; }
div[data-testid="stChatMessage"] { background: rgba(255,255,255,0.05); border-radius:16px; border:1px solid rgba(255,255,255,0.08); }
</style>
""", unsafe_allow_html=True)

# --- HEADER HTML ---
st.markdown("""
<div class="top-nav">
  <div class="logo">⚖️ CYBER LAW <span style="font-weight:400; color:#94A3B8">AI</span></div>
  <div style="display:flex; gap:10px;">
    <div class="badge">● NCCIA Verified</div>
    <div class="helpline">Helpline 1799</div>
  </div>
</div>
<div class="hero">
  <h1>Pakistan's First <span>AI Lawyer</span><br>for Cyber Crime</h1>
  <p>Instant PECA 2016 sections, punishment details & NCCIA complaint drafting. Official sources only.</p>
</div>
""", unsafe_allow_html=True)

# --- STATS ---
c1,c2,c3 = st.columns(3)
c1.markdown('<div class="stat-card"><div style="color:#94A3B8;font-size:12px">PECA SECTIONS</div><div style="color:white;font-size:20px;font-weight:700">40+ Covered</div></div>', unsafe_allow_html=True)
c2.markdown('<div class="stat-card"><div style="color:#94A3B8;font-size:12px">NCCIA PORTAL</div><div style="color:white;font-size:20px;font-weight:700">Direct Filing</div></div>', unsafe_allow_html=True)
c3.markdown('<div class="stat-card"><div style="color:#94A3B8;font-size:12px">RESPONSE</div><div style="color:white;font-size:20px;font-weight:700">24/7 AI Lawyer</div></div>', unsafe_allow_html=True)

# --- BACKEND ---
try:
    client = Groq(api_key=st.secrets["GROQ_API_KEY"])
except:
    st.error("Add GROQ_API_KEY in Secrets"); st.stop()

def split_text(t, size=800, overlap=150):
    return [t[i:i+size] for i in range(0,len(t),size-overlap) if len(t[i:i+size])>100]

@st.cache_resource
def load_kb():
    docs, urls = [], []
    try:
        with open("cyber_law_links.txt") as f:
            links=[l.strip() for l in f if l.strip()]
    except: links=[]
    for url in links:
        try:
            if url.endswith(".pdf"):
                r=requests.get(url, timeout=20)
                doc=fitz.open(stream=r.content, filetype="pdf")
                txt="".join([p.get_text() for p in doc])
            else:
                r=requests.get(url, timeout=15, headers={"User-Agent":"Mozilla/5.0"})
                txt=BeautifulSoup(r.text, "html.parser").get_text(" ")
            for ch in split_text(txt):
                docs.append(ch); urls.append(url)
        except: continue
    if not docs:
        docs=["PECA 3 Hacking 6 months jail. PECA 20 Dignity 3 years. PECA 21 Modesty 5 years. PECA 26A Fake news 3 years. NCCIA complaint.nccia.gov.pk Helpline 1799"]*5
        urls=["https://nccia.gov.pk"]*5
    vec=TfidfVectorizer(stop_words="english"); mat=vec.fit_transform(docs)
    return docs, urls, vec, mat

def retrieve(q, docs, vec, mat):
    qv=vec.transform([q]); scores=cosine_similarity(qv, mat).flatten()
    top=scores.argsort()[::-1][:5]; return [docs[i] for i in top]
def get_answer(q, context):
    try:
        prompt = f"You are Pakistan Cyber Law Expert PECA 2016 NCCIA. RULE: Reply in SAME language as user's question. If English then English, if Urdu then Urdu, if Hindi then Hindi, if Roman then Roman. Never mix. Context: {context} Question: {q} Must mention PECA Section, Punishment, NCCIA portal complaint.nccia.gov.pk, Helpline 1799."
        res=client.chat.completions.create(
            model="openai/gpt-oss-120b",
            messages=[{"role":"user","content":prompt}],
            temperature=0.2,
            max_tokens=900
        )
        return res.choices[0].message.content
    except Exception as e:
        return f"Error: {e}"
docs, srcs, vec, mat = load_kb()

# --- CHAT CARD HEADER ---
st.markdown(f'<div class="chat-card"><div style="display:flex;justify-content:space-between"><b style="color:white">💬 Chat with AI Lawyer</b><span style="background:#132A2A;color:#34D399;padding:4px 10px;border-radius:20px;font-size:11px">● {len(docs)} chunks loaded • gpt-oss-120b</span></div>', unsafe_allow_html=True)

if "messages" not in st.session_state: st.session_state["messages"]=[]

# QUICK CHIPS
ch1,ch2,ch3,ch4 = st.columns(4)
if ch1.button("Hacking?"): st.session_state["temp_q"]="Hacking punishment PECA?"
if ch2.button("PECA 26A?"): st.session_state["temp_q"]="PECA 26A kya hai?"
if ch3.button("FB Hacked"): st.session_state["temp_q"]="My Facebook account hacked"
if ch4.button("NCCIA?"): st.session_state["temp_q"]="How to file NCCIA complaint?"

for m in st.session_state["messages"]:
    with st.chat_message(m["role"]): st.write(m["content"])

q = st.chat_input("Apna sawal likhein... e.g., mera WhatsApp hack hogya hai")
final_q = st.session_state.pop("temp_q", None) or q

if final_q:
    st.session_state["messages"].append({"role":"user","content":final_q})
    with st.chat_message("user"): st.write(final_q)
    with st.chat_message("assistant"):
        with st.spinner("AI Lawyer soch raha hai..."):
            ctx=retrieve(final_q, docs, vec, mat)
            ans=get_answer(final_q, "\n".join(ctx))
            st.write(ans)
    st.session_state["messages"].append({"role":"assistant","content":ans})

st.markdown('</div>', unsafe_allow_html=True)
st.markdown('<p style="text-align:center;color:#475569;font-size:11px;margin-top:30px">Based on Official NCCIA Documents | PECA Act 2016 | Disclaimer: Not a lawyer, for info only.</p>', unsafe_allow_html=True)
