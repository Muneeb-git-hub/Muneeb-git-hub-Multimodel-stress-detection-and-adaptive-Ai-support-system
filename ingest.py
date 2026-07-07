import os
import glob
from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_ollama import OllamaEmbeddings
from langchain_community.vectorstores import FAISS

def main():
    docs_dir = "./clinical_docs"
    vector_store_path = "./models/vector_store"
    
    print(f"Loading PDFs from {docs_dir}...")
    pdf_files = glob.glob(os.path.join(docs_dir, "*.pdf"))
    
    if not pdf_files:
        print("No PDF files found in clinical_docs/")
        return
        
    documents = []
    for file in pdf_files:
        print(f"Loading {file}...")
        loader = PyPDFLoader(file)
        documents.extend(loader.load())
        
    print(f"Loaded {len(documents)} pages.")
    
    print("Splitting text into chunks...")
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs = text_splitter.split_documents(documents)
    print(f"Split into {len(docs)} chunks.")
    
    print("Initializing Ollama embeddings (mxbai-embed-large:latest)...")
    embeddings = OllamaEmbeddings(
        model="mxbai-embed-large:latest",
        base_url="http://localhost:11434"
    )
    
    print("Building FAISS vector store...")
    vector_store = FAISS.from_documents(docs, embeddings)
    
    os.makedirs(os.path.dirname(vector_store_path), exist_ok=True)
    vector_store.save_local(vector_store_path)
    print(f"Vector store successfully saved to {vector_store_path}")
    print("You can now test the Q&A RAG API endpoint.")

if __name__ == "__main__":
    main()