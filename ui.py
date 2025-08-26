import streamlit as st
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain.vectorstores import FAISS
from langchain.chains import RetrievalQA

# Load FAISS DB
db = FAISS.load_local(
    "faiss_index",
    OpenAIEmbeddings(openai_api_key="sk-proj-....."),
    allow_dangerous_deserialization=True
)

# Create retriever and LLM
retriever = db.as_retriever(search_kwargs={"k": 3})
llm = ChatOpenAI(model="gpt-4o-mini", openai_api_key="sk-proj-.....")
qa_chain = RetrievalQA.from_chain_type(llm, retriever=retriever)

# Streamlit UI
st.title("🩺 Healthcare Knowledge Assistant")
st.write("Ask me healthcare-related questions based on your documents.")

# Input
query = st.text_input("Enter your question:")

if query:
    with st.spinner("Searching..."):
        result = qa_chain.run(query)
    st.subheader("Answer")
    st.write(result)
