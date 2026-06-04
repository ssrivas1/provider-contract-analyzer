import streamlit as st
import anthropic
import os
import json
import numpy as np
from dotenv import load_dotenv
from pypdf import PdfReader
from sentence_transformers import SentenceTransformer

load_dotenv()
client = anthropic.Anthropic(api_key=os.getenv("ANTHROPIC_API_KEY"))

# ── page config ──────────────────────────────────────────────
st.set_page_config(page_title="Provider Contract Analyzer", page_icon="🏥")
st.title("🏥 Provider Contract Analyzer")
st.write("Upload a provider contract to extract key terms and identify compliance issues.")

# ── load embedding model once ─────────────────────────────────
@st.cache_resource
def load_embedding_model():
    return SentenceTransformer('all-MiniLM-L6-v2')

embedding_model = load_embedding_model()

# ── helper functions ──────────────────────────────────────────
def extract_text_from_pdf(uploaded_file):
    reader = PdfReader(uploaded_file)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text, len(reader.pages)

def split_into_chunks(text, chunk_size=1000, overlap=200):
    chunks = []
    start = 0
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunks.append(text[start:end])
        start += chunk_size - overlap
    return chunks

def create_embeddings(chunks):
    return embedding_model.encode(chunks)

def find_relevant_chunks(query, chunks, embeddings, top_k=5):
    query_embedding = embedding_model.encode([query])
    similarities = np.dot(embeddings, query_embedding.T).flatten()
    top_indices = np.argsort(similarities)[-top_k:][::-1]
    return [chunks[i] for i in top_indices]

def extract_field(field_name, query, chunks, embeddings):
    relevant = find_relevant_chunks(query, chunks, embeddings)
    context = "\n\n".join(relevant)
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=512,
        system="""You are a healthcare contract analyst. Extract ONLY the requested field from the context. 
        Return a JSON object with a single key 'value'. 
        Use null if not found. No extra text.""",
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nExtract: {field_name}\n\nReturn only JSON like: {{\"value\": ...}}"
        }]
    )
    try:
        raw = response.content[0].text.strip()
        # Remove markdown backticks if present
        clean = raw.replace("```json", "").replace("```", "").strip()
        # Extract just the JSON object
        start = clean.find("{")
        end = clean.rfind("}") + 1
        json_str = clean[start:end]
        return json.loads(json_str).get("value")
    except Exception as e:
        return None

def answer_question(question, chunks, embeddings):
    relevant = find_relevant_chunks(question, chunks, embeddings)
    context = "\n\n".join(relevant)
    response = client.messages.create(
        model="claude-sonnet-4-5",
        max_tokens=1024,
        system="You are a healthcare contract analyst. Answer questions using ONLY the context provided. If the answer isn't in the context, say so clearly.",
        messages=[{
            "role": "user",
            "content": f"Context:\n{context}\n\nQuestion: {question}"
        }]
    )
    return response.content[0].text

# ── main app ──────────────────────────────────────────────────
uploaded_file = st.file_uploader("Upload Provider Contract (PDF)", type="pdf")

if uploaded_file:
    st.success(f"✅ Loaded: {uploaded_file.name}")

    with st.spinner("Reading and processing contract..."):
        full_text, num_pages = extract_text_from_pdf(uploaded_file)
        chunks = split_into_chunks(full_text)
        embeddings = create_embeddings(chunks)

    st.info(f"📄 {num_pages} pages → {len(chunks)} chunks → {embeddings.shape[1]} dimensional embeddings")

    # ── extraction ────────────────────────────────────────────
    if st.button("🔍 Analyze Contract"):
        st.write("## 📋 Extracted Contract Terms")

        fields = {
            "provider_name": "What is the name of the provider or provider organization?",
            "effective_date": "What is the contract effective date or start date?",
            "termination_date": "What is the contract termination date or end date?",
            "timely_filing_days": "How many days does the provider have to submit claims? What is the timely filing limit in days?",
            "termination_notice_days": "How many days notice is required to terminate the contract?",
            "reimbursement_basis": "What is the reimbursement basis or payment methodology?",
            "dispute_resolution_days": "How many days are allowed for dispute resolution or claims disputes?",
        }

        extracted = {}
        progress = st.progress(0)

        for i, (field, query) in enumerate(fields.items()):
            with st.spinner(f"Extracting {field.replace('_', ' ')}..."):
                extracted[field] = extract_field(field, query, chunks, embeddings)
            progress.progress((i + 1) / len(fields))

        # ── metrics ───────────────────────────────────────────
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Timely Filing", f"{extracted.get('timely_filing_days') or 'Not found'} {'days' if extracted.get('timely_filing_days') else ''}")
        with col2:
            st.metric("Termination Notice", f"{extracted.get('termination_notice_days') or 'Not found'} {'days' if extracted.get('termination_notice_days') else ''}")
        with col3:
            st.metric("Dispute Resolution", f"{extracted.get('dispute_resolution_days') or 'Not found'} {'days' if extracted.get('dispute_resolution_days') else ''}")

        st.write("### 📊 Full Extracted Data")
        st.json(extracted)

        # ── compliance flags ──────────────────────────────────
        st.write("### 🚨 Compliance Flags")
        flags = []
        if not extracted.get('timely_filing_days'):
            flags.append("⚠️ Timely filing limit not found — check attachments")
        if not extracted.get('termination_notice_days'):
            flags.append("⚠️ Termination notice period not found — check attachments")
        if not extracted.get('termination_date'):
            flags.append("⚠️ Contract end date not specified — evergreen contract?")
        if not extracted.get('dispute_resolution_days'):
            flags.append("⚠️ Dispute resolution timeline not found")

        if flags:
            for flag in flags:
                st.warning(flag)
        else:
            st.success("✅ All key terms found")

        st.session_state.chunks = chunks
        st.session_state.embeddings = embeddings

    # ── Q&A section ───────────────────────────────────────────
    if "chunks" in st.session_state:
        st.write("---")
        st.write("## 💬 Ask Questions About This Contract")

        if "chat_history" not in st.session_state:
            st.session_state.chat_history = []

        for msg in st.session_state.chat_history:
            with st.chat_message(msg["role"]):
                st.write(msg["content"])

        question = st.chat_input("Ask anything about this contract...")

        if question:
            st.session_state.chat_history.append({"role": "user", "content": question})
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Searching contract..."):
                    answer = answer_question(question, st.session_state.chunks, st.session_state.embeddings)
                st.write(answer)

            st.session_state.chat_history.append({"role": "assistant", "content": answer})