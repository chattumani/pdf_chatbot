import streamlit as st
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings, ChatOpenAI
from langchain_community.vectorstores import FAISS
import os
from dotenv import load_dotenv

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

# Load API key
load_dotenv()
os.environ["OPENAI_API_KEY"] = os.getenv("OPENAI_API_KEY")

# Prompt template
prompt = ChatPromptTemplate.from_template("""
Answer the question based only on the context below.

Context:
{context}

Question:
{question}
""")

# LLM + Chain (NEW LCEL)
llm = ChatOpenAI()
chain = prompt | llm | StrOutputParser()

st.set_page_config(page_title="PDF Chatbot", layout="wide")
st.title("📄 PDF Chatbot (RAG)")

uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    # Save PDF
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    # Load PDF
    loader = PyPDFLoader("temp.pdf")
    documents = loader.load()

    # Chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,
        chunk_overlap=50
    )
    chunks = text_splitter.split_documents(documents)

    # Embeddings
    embeddings = OpenAIEmbeddings()

    # Vector DB
    vectorstore = FAISS.from_documents(chunks, embeddings)

    query = st.text_input("Ask something from your PDF")

    if query:
        # Retrieve relevant docs
        docs = vectorstore.similarity_search(query, k=3)

        # Convert to context
        context = "\n\n".join([doc.page_content for doc in docs])

        # Generate response (NEW WAY)
        response = chain.invoke({
            "context": context,
            "question": query
        })

        st.subheader("💬 Answer:")
        st.write(response)

        st.subheader("📚 Source Chunks:")
        for i, doc in enumerate(docs):
            st.write(f"Chunk {i+1}:")
            st.write(doc.page_content[:300] + "...")