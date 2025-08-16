from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate
from langchain_community.vectorstores import FAISS
from langchain_community.chat_models import ChatOllama
from langchain_huggingface import HuggingFaceEmbeddings
import os
from langchain_google_genai import ChatGoogleGenerativeAI
from dotenv import load_dotenv

load_dotenv()
gemini_key = os.getenv("GEMINI_API_KEY")

DB_FAISS_PATH = "vectorstore/db_faiss"

def get_vectorstore():
    embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')
    return FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)

def get_prompt():
    template = """Use the context below to answer the question.
If you don't know the answer, say you don't know. Only use the provided context.

Context: {context}
Question: {question}

Answer:"""
    return PromptTemplate(input_variables=["context", "question"], template=template)

# def get_llm():
#     return ChatOllama(model="mistral", temperature=0.5)

def get_llm():
    return ChatGoogleGenerativeAI(
    model="gemini-2.0-flash",
    temperature=0.5,
    api_key=gemini_key
)

def build_qa_chain():
    vectorstore = get_vectorstore()
    llm = get_llm()
    prompt = get_prompt()

    return RetrievalQA.from_chain_type(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 3}),
        chain_type="stuff",
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
