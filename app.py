import os
import streamlit as st
from supabase import create_client
from sentence_transformers import SentenceTransformer

# ---------- CONFIG ----------
SUPABASE_URL = os.environ.get("SUPABASE_URL")
SUPABASE_KEY = os.environ.get("SUPABASE_KEY")

# ---------- INIT ----------
@st.cache_resource
def load_resources():
    if not SUPABASE_URL or not SUPABASE_KEY:
        raise RuntimeError("Missing SUPABASE_URL or SUPABASE_KEY environment variables.")
    supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
    embedder = SentenceTransformer("all-MiniLM-L6-v2")
    return supabase, embedder

def retrieve(question, top_k=5):
    supabase, embedder = load_resources()
    q_emb = embedder.encode([question], normalize_embeddings=True)[0].tolist()
    res = supabase.rpc(
        "match_chunks",
        {"query_embedding": q_emb, "match_count": top_k}
    ).execute()
    return res.data or []

# ---------- UI ----------
st.set_page_config(page_title="Ask My Sources", page_icon="🔎")
st.title("🔎 Ask My Sources")

question = st.text_input("Ask a question")
top_k = st.slider("Number of results", 3, 10, 5)

if st.button("Search"):
    if not question.strip():
        st.error("Please type a question.")
    else:
        with st.spinner("Searching..."):
            hits = retrieve(question, top_k)

        if not hits:
            st.info("No results found.")
        else:
            best = hits[0]
            st.subheader("Best match")
            st.write(best["content"])
            st.write("Source:", best["metadata"].get("source_url"))

            st.divider()
            st.subheader("More matches")
            for r in hits[1:]:
                with st.expander("Show more"):
                    st.write(r["content"])
                    st.write("Source:", r["metadata"].get("source_url"))
