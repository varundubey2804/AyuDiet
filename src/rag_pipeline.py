import os
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_community.vectorstores import FAISS

MODEL_PATH = "models/faiss_index"

def init_rag():
    """
    Load the existing FAISS vectorstore and initialize Groq LLM.
    """
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

    # Check if vectorstore exists
    if os.path.exists(MODEL_PATH):
        print("✅ Loading existing FAISS vectorstore...")
        # allow_dangerous_deserialization is required for local pickle files in newer LangChain versions
        vectorstore = FAISS.load_local(
            MODEL_PATH, 
            embeddings, 
            allow_dangerous_deserialization=True
        )
    else:
        raise FileNotFoundError(f"❌ Vectorstore not found at {MODEL_PATH}. Run create_vectorstore.py first.")

    retriever = vectorstore.as_retriever(search_kwargs={"k": 3})

    # Initialize Groq LLM
    llm = ChatGroq(model_name="llama3-8b-8192")
    
    return retriever, llm