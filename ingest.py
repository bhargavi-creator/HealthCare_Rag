import os
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import TextLoader
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings

DATA_DIR = "data"
files = ["blood_thinners.txt", "calla_lily.txt", "celiac.txt"]

docs = []
for fname in files:
    path = os.path.join(DATA_DIR, fname)
    if not os.path.exists(path):
        print(f"⚠️ File not found: {path}")
        continue
    loader = TextLoader(path, encoding="utf-8")
    docs.extend(loader.load())

if not docs:
    raise RuntimeError("❌ No documents loaded. Please check your data/ folder.")

splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(docs)

embeddings = OpenAIEmbeddings(api_key="sk-proj-.....")
db = FAISS.from_documents(chunks, embeddings)
db.save_local("faiss_index")

print(f"✅ Vector DB created with {len(chunks)} chunks and saved to faiss_index")