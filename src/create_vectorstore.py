import os
from langchain_community.document_loaders import CSVLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings

def create_vectorstore(data_path="data/AyurGenixAI_Dataset.csv"):
    if not os.path.exists(data_path):
        print(f"❌ Error: Data file not found at {data_path}")
        return

    print("📥 Loading CSV data...")
    # CSVLoader is better for structured data than TextLoader
    loader = CSVLoader(file_path=data_path, encoding="utf-8")
    docs = loader.load()

    print(f"📄 Loaded {len(docs)} rows/documents.")

    # Split documents (Optional for CSV rows, but good if rows are very long)
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    chunks = splitter.split_documents(docs)

    print("🧠 Generating Embeddings (this may take time)...")
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    
    # Create FAISS vectorstore
    vectorstore = FAISS.from_documents(chunks, embeddings)
    
    # Save locally
    save_path = "models/faiss_index"
    vectorstore.save_local(save_path)

    print(f"✅ Vectorstore saved successfully to {save_path}!")

if __name__ == "__main__":
    create_vectorstore()