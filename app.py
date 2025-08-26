import os
from langchain_community.vectorstores import FAISS
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain.chains import RetrievalQA

# ================================
# 1. SETUP API KEY
# ================================
os.environ["OPENAI_API_KEY"] = "sk-proj-...."


# ================================
# 2. LOAD FAISS INDEX
# ================================
# Make sure you already created "faiss_index" from your healthcare documents
embeddings = OpenAIEmbeddings()
db = FAISS.load_local("faiss_index", embeddings, allow_dangerous_deserialization=True)


# Create retriever
retriever = db.as_retriever(search_kwargs={"k": 3})

# ================================
# 3. BUILD RAG CHAIN
# ================================
llm = ChatOpenAI(model="gpt-4", temperature=0)  # deterministic answers
qa = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)

# ================================
# 4. INTERACTIVE Q&A LOOP
# ================================
print("💊 Healthcare Knowledge Assistant (type 'exit' to quit)")
while True:
    query = input("\nAsk a health question: ")
    if query.lower() in ["exit", "quit"]:
        print("Goodbye 👋")
        break

    answer = qa.run(query)
    print("\n🤖:", answer)
