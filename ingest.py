import os
from sentence_transformers import SentenceTransformer
import faiss
import pickle
import numpy as np
from PyPDF2 import PdfReader

# Create folder if not exists
os.makedirs("faiss_index", exist_ok=True)

# Load PDF
reader = PdfReader("data/project_doc.pdf")
text = ""

for page in reader.pages:
    if page.extract_text():
        text += page.extract_text()

# Split text into chunks
chunks = [text[i:i+500] for i in range(0, len(text), 500)]

print(f"Total chunks: {len(chunks)}")

# Load embedding model
model = SentenceTransformer("all-MiniLM-L6-v2")

# Convert text to embeddings
embeddings = model.encode(chunks)

# Create FAISS index
dimension = embeddings.shape[1]
index = faiss.IndexFlatL2(dimension)
index.add(np.array(embeddings))

# Save index
faiss.write_index(index, "faiss_index/index.faiss")

# Save chunks
with open("faiss_index/index.pkl", "wb") as f:
    pickle.dump(chunks, f)

print("✅ FAISS index created successfully!")