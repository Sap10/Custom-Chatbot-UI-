import os
import streamlit as st
import pdfplumber
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_classic.chains import RetrievalQA
from dotenv import load_dotenv

load_dotenv()

# Hardcoding API keys directly in code isn't best practice, 
# but keeping it here as per your original setup so it works out of the box.

st.header("My First Chatbot")

with st.sidebar:
    st.title("Your Documents")
    file = st.file_uploader("Upload a PDF file and start asking questions", type="pdf")

# 1. Check if a file actually exists before doing anything else
if file is not None:
    
    # Extract content from the pdf
    with pdfplumber.open(file) as pdf:
        text = ""
        for page in pdf.pages:
            if page.extract_text(): # Safe check in case a page is just an image
                text += page.extract_text() + "\n"

    # Split text into chunks
    text_splitter = RecursiveCharacterTextSplitter(
        separators=["\n\n", "\n", ". ", " ", ", "],
        chunk_size=1000,
        chunk_overlap=200
    )
    chunks = text_splitter.split_text(text)

    # 2. Wrap expensive steps so they only run inside this block
    # Generating embeddings
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2"
    )

    # Store into vector database (Using from_texts because chunks is a list of strings)
    vectorstore = Chroma.from_texts(
        texts=chunks,
        embedding=embeddings,
        persist_directory="chroma_db"
    )

    # Setup retriever
    retriever = vectorstore.as_retriever(search_kwargs={"k": 4}) 

    # Initialize LLM & QA Chain
    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",      
        temperature=0.7
    )

    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True
    )

    # 3. Ask questions section (Only visible after a document is uploaded)
    st.write("---")
    user_question = st.text_input("Type your question here:")

    if user_question:
        with st.spinner("Thinking..."): # Nice UX touch
            response = qa_chain.invoke({"query": user_question})
            st.write(response['result'])

else:
    # Friendly reminder if they haven't uploaded a file yet
    st.info("Please upload a PDF document in the sidebar to get started.")