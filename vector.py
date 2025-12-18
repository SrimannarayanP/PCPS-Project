# vector.py


from langchain_text_splitters import RecursiveCharacterTextSplitter

# Try to import Ollama Embeddings + FAISS. If your environment uses different packages, adapt imports.
try:
    from langchain_ollama.embeddings import OllamaEmbeddings
except Exception:
    # Some installations expose embeddings differently; user likely already has langchain_ollama.
    OllamaEmbeddings = None

try:
    from langchain_community.vectorstores import FAISS
except Exception:
    FAISS = None

def build_retriever(full_text: str, chunk_size: int = 1000, chunk_overlap: int = 200, embedding_model: str = "llama3.2", k: int = 8):
    """
    Split text into chunks, build embeddings with OllamaEmbeddings (if available),
    and create a FAISS retriever. Returns a retriever object supporting:
      - get_relevant_documents(query)
      - or invoke(query) as fallback (previous code compatibility)
    """
    splitter = RecursiveCharacterTextSplitter(chunk_size=chunk_size, chunk_overlap=chunk_overlap)
    chunks = splitter.split_text(full_text)

    if OllamaEmbeddings is None or FAISS is None:
        raise RuntimeError("Required embeddings/vectorstore packages not found. Install langchain_ollama and langchain-community/FAISS.")

    embed = OllamaEmbeddings(model=embedding_model)  # may call Ollama to compute embeddings
    vectorstore = FAISS.from_texts(chunks, embed)
    # return a retriever that uses top-k search
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    return retriever
