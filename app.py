import streamlit as st
from langchain_community.document_loaders import PyMuPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_groq import ChatGroq
from langchain_classic.chains import RetrievalQA

import tempfile
import os

@st.cache_resource 
def load_embeddings():
    return HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

@st.cache_resource
def load_llm():
    return ChatGroq(
        model_name="llama-3.3-70b-versatile",
        temperature=0.7
    )

def main():
    st.set_page_config(page_title="PDF RAG Chat", layout="wide")
    st.title("PDF RAG Chat")
    st.write("Upload a PDF file")
    uploaded_file=st.file_uploader("Select a PDF file",type="pdf")
    if uploaded_file is not None:
        with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
            tmp.write(uploaded_file.read())
            tmp_path=tmp.name  
        
        loader= PyMuPDFLoader(tmp_path)
        documents=loader.load()
        
        splitter=RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=500)
        chunks=splitter.split_documents(documents)
        
        embeddings=load_embeddings()
        vectorstore=FAISS.from_documents(chunks,embeddings)
        retriever =vectorstore.as_retriever()
        
        llm = load_llm()
        qa_chain = RetrievalQA.from_chain_type(llm=llm, retriever=retriever)
        question = st.text_input("Ask a question about your PDF:")

        if st.button("Ask") and question.strip():
            with st.spinner("Searching your PDF..."):
                answer = qa_chain.invoke({"query": question})
                st.success(answer["result"])

        os.unlink(tmp_path)


main()