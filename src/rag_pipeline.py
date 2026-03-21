import os
from langchain_ollama import OllamaEmbeddings, OllamaLLM
from langchain_community.vectorstores import FAISS

MODEL_PATH = "models/faiss_index"

def init_rag():
    """
    Load the existing FAISS vectorstore and initialize Ollama LLM.
    """
    embeddings = OllamaEmbeddings(model="nomic-embed-text")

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

    # Initialize LLM
    llm = OllamaLLM(model="llama3")
    
    return retriever, llm