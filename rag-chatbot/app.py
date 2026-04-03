import os
import logging
from dotenv import load_dotenv
load_dotenv()

from fastapi import FastAPI
from fastapi.responses import HTMLResponse
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS
from langchain_classic.chains import RetrievalQA

logging.basicConfig(level=logging.INFO)

app = FastAPI()
qa = None

data_dir = "data"
vectorstore_dir = "vectorstore"
os.makedirs(data_dir, exist_ok=True)
os.makedirs(vectorstore_dir, exist_ok=True)

pdf_path = os.path.join(data_dir, "sample.pdf")

if not os.environ.get("GROQ_API_KEY"):
    logging.error("GROQ_API_KEY environment variable is missing. RAG will not be initialized.")
else:
    if os.path.exists(pdf_path):
        logging.info(f"Loading document: {pdf_path}")
        loader = PyPDFLoader(pdf_path)
        documents = loader.load()

        logging.info("Splitting documents...")
        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50
        )
        docs = text_splitter.split_documents(documents)

        logging.info("Creating embeddings and vectorstore...")
        embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
        vectorstore = FAISS.from_documents(docs, embeddings)
        vectorstore.save_local(vectorstore_dir)

        logging.info("Building retriever and QA chain...")
        retriever = vectorstore.as_retriever()
        llm = ChatGroq(model_name="llama-3.1-8b-instant")
        
        qa = RetrievalQA.from_chain_type(
            llm=llm,
            retriever=retriever
        )
        logging.info("RAG initialization complete. Ready for queries!")
    else:
        logging.warning(f"No document found at {pdf_path}. Please add a PDF to the data folder and restart.")

@app.get("/ask")
def ask(query: str):
    logging.info(f"Query: {query}")
    if qa is None:
        return {"error": "RAG chain not initialized. Check server logs (missing GROQ_API_KEY or sample.pdf)."}
    try:
        result = qa.invoke({"query": query})
        return {"answer": result.get("result", "")}
    except Exception as e:
        logging.error(f"Error processing query: {e}")
        return {"error": str(e)}

@app.get("/", response_class=HTMLResponse)
async def read_root():
    try:
        with open("templates/index.html", "r", encoding="utf-8") as f:
            return f.read()
    except FileNotFoundError:
        return "<h1>UI not found. Please ensure templates/index.html exists.</h1>"
