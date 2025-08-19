from fastapi import FastAPI
from app.models import QueryRequest, QueryResponse, SourceDoc
from app.rag_pipeline import build_qa_chain
import os
from fastapi.middleware.cors import CORSMiddleware


from fastapi import FastAPI, UploadFile, File, Form
from fastapi.middleware.cors import CORSMiddleware
from langchain_community.document_loaders import PyPDFLoader, TextLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.chat_models import ChatOllama
from pydantic import BaseModel
from typing import List
import tempfile, os

from fastapi import UploadFile, File
from langchain_ollama import ChatOllama
#from langchain_community.chat_models import ChatOllama
from PIL import Image
import base64
import io
import requests
from .services.ollama_llm import ask_text, ask_image
from .services.file_utils import is_image, is_pdf, encode_image_to_base64
import os
from langchain_google_genai import ChatGoogleGenerativeAI, GoogleGenerativeAI
from dotenv import load_dotenv
import pprint
import json

load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

app = FastAPI()
qa_chain = build_qa_chain()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # Change to your frontend domain in production
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.post("/query", response_model=QueryResponse)
def query_llm(request: QueryRequest):
    response = qa_chain.invoke({'query': request.query})

    result = response["result"]
    source_docs = response["source_documents"]

    sources = []
    for doc in source_docs:
        meta = doc.metadata
        sources.append(SourceDoc(
            page=meta.get("page_label", meta.get("page", -1)),
            source=os.path.basename(meta.get("source", "unknown")),
            snippet=doc.page_content.strip()[:300]
        ))

    return QueryResponse(result=result, sources=sources)




# Function to split documents into chunks
def split_documents(docs, chunk_size=300, chunk_overlap=100):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap
    )
    return splitter.split_documents(docs)

# Prompt template
def get_prompt():
    template = """Use the following context to answer the user's question.
If you don't know the answer, say you don't know. Only use the provided context, do not make up an answer, and give answer in a well formatted way in an effective manner.

Context: {context}
Question: {question}

Answer:"""
    return PromptTemplate(input_variables=["context", "question"], template=template)

# Ollama LLM instance
# def get_llm():
#     return ChatOllama(model="mistral", temperature=0.5)

def get_llm():
    return ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.6,
    api_key=gemini_key
)

def get_llm2():
    return GoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.6,
    api_key=gemini_key
)

# Embedding model
def get_embeddings():
    return HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

@app.post("/upload-query", response_model=QueryResponse)
async def upload_and_query(file: UploadFile = File(...), query: str = Form(...)):
    prompt_with_context = f"\n\nQuery: {query} """" Analyze the document, give answer in a valid JSON format and provide insights based on the context given in the query. Please provide a clear and concise summary of the main points, key findings, and any relevant recommendations or next steps.

Return your answer in the following keys:
    - Summary: A brief overview of the document's content and main themes.
    - Key Findings: A list of the most important points or discoveries made in the document.
    - Recommendations: Any suggested actions or next steps based on the analysis.
    - Insights: Any additional observations or perspectives that can provide further context or understanding.

Please use a formal and objective tone, and avoid any biased or speculative language.""" 
    
    if file.filename is None:
       return {"error": "No filename provided for uploaded file."}
    ext = os.path.splitext(file.filename)[1].lower()
    if ext not in [".pdf", ".txt"]:
        return {"result": "Unsupported file format", "sources": []}

    # Save file to temp path
    with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name

    try:
        # Load content
        loader = PyPDFLoader(tmp_path) if ext == ".pdf" else TextLoader(tmp_path)
        docs = loader.load()

        # Split, embed, and build FAISS
        split_docs = split_documents(docs)
        vectorstore = FAISS.from_documents(split_docs, get_embeddings())

        # Retrieval QA Chain
        qa = RetrievalQA.from_chain_type(
            llm=get_llm(),
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={"prompt": get_prompt()}
        )

        # Invoke LLM
        result = qa.invoke({"query": prompt_with_context})
        source_docs = result["source_documents"]
        print("result", result['result'])

        cleaned_json_string = result['result'].strip().removeprefix("```json\n").removesuffix("```")
        structured_data = json.loads(cleaned_json_string)

        
        sources = []
        for doc in source_docs:
            meta = doc.metadata
            sources.append(SourceDoc(
                page=meta.get("page_label", meta.get("page", -1)),
                source=os.path.basename(meta.get("source", "uploaded")),
                snippet=doc.page_content.strip()[:300].replace("\n", " ")
            ))

        return QueryResponse(result=structured_data, sources=sources)

    finally:
        os.remove(tmp_path)

# Function to handle question answering

# Function to handle image analysis

@app.post("/analyze-image/")
async def analyze_image(file: UploadFile = File(...), question: str = Form(...)):
    image_bytes = await file.read()
    image_b64 = base64.b64encode(image_bytes).decode("utf-8")

    payload = {
        "model": "llava",
        "prompt": get_prompt().format(context="", question=question),
        "images": [image_b64],
        "stream": False
    }

    try:
        response = requests.post("http://localhost:11434/api/generate", json=payload)
        result = response.json()["response"]
        return {"result": result}
    except Exception as e:
        return {"error": str(e)}


# a unified FastAPI endpoint that handles both text and image queries
@app.post("/ask")
async def ask(question: str = Form(...), file: UploadFile = File(None)):
    if file is None:
        return {"result": ask_text(question)}

    if file.filename is None:
        return {"error": "No filename provided for uploaded file."}
    ext = file.filename.lower()
    _, ext_pdf = os.path.splitext(ext)
    if is_image(ext):
        image_bytes = await file.read()
        image_b64 = encode_image_to_base64(image_bytes)
        return {"result": ask_image(get_prompt().format(context="", question=question), image_b64)}

    elif is_pdf(ext_pdf):
    # Save file to temp path
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
          tmp.write(await file.read())
          tmp_path = tmp.name

        try:
        # Load content
          loader = PyPDFLoader(tmp_path) if ext_pdf == ".pdf" else TextLoader(tmp_path)
          docs = loader.load()

        # Split, embed, and build FAISS
          split_docs = split_documents(docs)
          vectorstore = FAISS.from_documents(split_docs, get_embeddings())

        # Retrieval QA Chain
          qa = RetrievalQA.from_chain_type(
            llm=get_llm(),
            retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
            chain_type="stuff",
            return_source_documents=True,
            chain_type_kwargs={"prompt": get_prompt()}
          )

        # Invoke LLM
          result = qa.invoke({"query": question})
          source_docs = result["source_documents"]

          sources = []
          for doc in source_docs:
            meta = doc.metadata
            sources.append(SourceDoc(
                page=meta.get("page_label", meta.get("page", -1)),
                source=os.path.basename(meta.get("source", "uploaded")),
                snippet=doc.page_content.strip()[:300].replace("\n", " ")
            ))
            
          return {
                "result": result["result"],
                "sources": sources
            }
        

        finally:
            os.remove(tmp_path) 

    else:
        return {"error": "Unsupported file format"}