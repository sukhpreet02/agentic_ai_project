import streamlit as st
from transformers import pipeline
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np

st.title("📊 Agentic AI Project Manager")

# Load models
embed_model = SentenceTransformer("all-MiniLM-L6-v2")
generator = pipeline("text-generation", model="google/flan-t5-base")

# Load FAISS index
index = faiss.read_index("faiss_index/index.faiss")

# Load stored text
with open("faiss_index/index.pkl", "rb") as f:
    texts = pickle.load(f)

# 🔍 Retrieve relevant data
def retrieve(query):
    emb = embed_model.encode([query])
    D, I = index.search(np.array(emb), k=3)
    return " ".join([texts[i] for i in I[0]])

# 🤖 Agent 1: Understanding
def understanding_agent(context):
    prompt = f"Explain this project in simple language:\n{context}"
    return generator(prompt, max_length=200)[0]['generated_text']

# 🤖 Agent 2: Task Planning
def planning_agent(context):
    prompt = f"Create a list of project tasks based on this:\n{context}"
    return generator(prompt, max_length=200)[0]['generated_text']

# 🤖 Agent 3: Risk Detection
def risk_agent(context):
    prompt = f"Identify risks and missing parts in this project:\n{context}"
    return generator(prompt, max_length=200)[0]['generated_text']

# 🤖 Agent 4: Next Steps
def next_step_agent(context):
    prompt = f"Suggest next steps for this project:\n{context}"
    return generator(prompt, max_length=200)[0]['generated_text']

# UI
query = st.text_input("Ask about your project document:")

if query:
    context = retrieve(query)

    st.subheader("📌 Understanding")
    st.write(understanding_agent(context))

    st.subheader("📋 Task Planning")
    st.write(planning_agent(context))

    st.subheader("⚠️ Risks & Gaps")
    st.write(risk_agent(context))

    st.subheader("➡️ Next Steps")
    st.write(next_step_agent(context))

st.warning("⚠️ This is an AI-generated response. Verify before use.")