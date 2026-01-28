import os
from dotenv import load_dotenv
import chromadb
from chromadb.config import Settings
from sentence_transformers import SentenceTransformer, CrossEncoder
from langchain_text_splitters import RecursiveCharacterTextSplitter
import asyncio
from fastapi.concurrency import run_in_threadpool

load_dotenv()

# Initialize ChromaDB client (persistent local storage) with settings to avoid httpx issues
CHROMA_DB_PATH = os.getenv("CHROMA_DB_PATH", "./chroma_data")
client = chromadb.PersistentClient(
    path=CHROMA_DB_PATH,
    settings=Settings(
        anonymized_telemetry=False,  # Disable telemetry to avoid httpx calls
        allow_reset=True
    )
)
COLLECTION_NAME = "agri_documents"
collection = client.get_or_create_collection(name=COLLECTION_NAME)

# Model paths - use local models if available, otherwise download from HuggingFace
MODELS_DIR = "./models"
# Using a smaller model as fallback if the large model fails
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"  # Smaller, faster model (384 dim)
EMBED_MODEL_PATH = os.path.join(MODELS_DIR, "all-MiniLM-L6-v2")
CROSS_ENCODER_NAME = 'cross-encoder/ms-marco-MiniLM-L-6-v2'
CROSS_ENCODER_PATH = os.path.join(MODELS_DIR, "ms-marco-MiniLM-L-6-v2")

# Check if local models exist
USE_LOCAL_EMBED = os.path.exists(EMBED_MODEL_PATH)
USE_LOCAL_CROSS = os.path.exists(CROSS_ENCODER_PATH)

if USE_LOCAL_EMBED:
    print(f"[chroma_service] Using local embedding model: {EMBED_MODEL_PATH}")
else:
    print(f"[chroma_service] Local model not found, will download: {EMBED_MODEL_NAME}")
    print(f"[chroma_service] Run 'python download_models.py' to download models locally")

if USE_LOCAL_CROSS:
    print(f"[chroma_service] Using local cross-encoder: {CROSS_ENCODER_PATH}")
else:
    print(f"[chroma_service] Local cross-encoder not found, will download: {CROSS_ENCODER_NAME}")

# Lazy load models on first use to avoid blocking server startup
_model = None
_cross_encoder = None

def get_model():
    """Lazy load embedding model"""
    global _model
    if _model is None:
        model_path = EMBED_MODEL_PATH if USE_LOCAL_EMBED else EMBED_MODEL_NAME
        print(f"[chroma_service] Loading embedding model from: {model_path}...")
        _model = SentenceTransformer(model_path)
        print(f"[chroma_service] Model loaded, dim={_model.get_sentence_embedding_dimension()}")
    return _model

def get_cross_encoder():
    """Lazy load cross-encoder model"""
    global _cross_encoder
    if _cross_encoder is None:
        model_path = CROSS_ENCODER_PATH if USE_LOCAL_CROSS else CROSS_ENCODER_NAME
        print(f"[chroma_service] Loading cross-encoder from: {model_path}...")
        _cross_encoder = CrossEncoder(model_path)
        print(f"[chroma_service] Cross-encoder loaded")
    return _cross_encoder

text_splitter = RecursiveCharacterTextSplitter(
    chunk_size=500,
    chunk_overlap=50
)


async def upsert_document(text, metadata=None, batch_size=50, chunk_offset=0):
    """
    Upsert document chunks into ChromaDB
    Accept doc_name and doc_url in metadata
    """
    model = get_model()  # Lazy load model
    doc_name = metadata.get("doc_name") if metadata else None
    doc_url = metadata.get("doc_url") if metadata else None
    chunks = text_splitter.split_text(text)
    total_chunks = len(chunks)
    
    for batch_start in range(0, total_chunks, batch_size):
        batch_chunks = chunks[batch_start:batch_start+batch_size]
        embeddings = await run_in_threadpool(model.encode, batch_chunks)
        embeddings = embeddings.tolist()
        
        ids = [f"chunk-{chunk_offset + batch_start + i}" for i in range(len(batch_chunks))]
        metadatas = []
        documents = []
        
        for i, chunk in enumerate(batch_chunks):
            chunk_metadata = {
                "text": chunk,
                "chunk_index": str(chunk_offset + batch_start + i)
            }
            if doc_name:
                chunk_metadata["doc_name"] = doc_name
            if doc_url:
                chunk_metadata["doc_url"] = doc_url
            
            metadatas.append(chunk_metadata)
            documents.append(chunk)
        
        # Upsert to ChromaDB (run in threadpool to avoid async issues)
        await run_in_threadpool(
            collection.upsert,
            ids=ids,
            embeddings=embeddings,
            documents=documents,
            metadatas=metadatas
        )
    
    return total_chunks


async def query_index(query, top_k=3, return_metadata=False):
    """
    Query the ChromaDB collection with cross-encoder re-ranking
    Step A: Retrieve a larger candidate pool
    Step B: Cross-Encoder scoring
    Step C: Sort by Cross-Encoder score
    Step D: Select top_k
    """
    model = get_model()  # Lazy load model
    cross_encoder = get_cross_encoder()  # Lazy load cross-encoder
    
    # Step A: Retrieve candidates
    candidate_k = top_k * 3
    query_emb = await run_in_threadpool(model.encode, [query])
    query_emb = query_emb[0].tolist()
    
    # Run ChromaDB query in threadpool to avoid httpx issues
    def do_query():
        return collection.query(
            query_embeddings=[query_emb],
            n_results=candidate_k
        )
    results = await run_in_threadpool(do_query)
    
    if not results or not results['documents'][0]:
        return [] if not return_metadata else []
    
    # Process results
    candidates = []
    for i, doc in enumerate(results['documents'][0]):
        candidate = {
            'metadata': results['metadatas'][0][i],
            'document': doc
        }
        candidates.append(candidate)
    
    # Step B: Cross-Encoder scoring
    pairs = [(query, c['document']) for c in candidates]
    scores = await run_in_threadpool(cross_encoder.predict, pairs)
    
    # Step C: Sort by Cross-Encoder score (descending)
    candidates_with_scores = [
        (c, s) for c, s in zip(candidates, scores)
    ]
    candidates_with_scores.sort(key=lambda x: x[1], reverse=True)
    
    # Step D: Select top_k
    top_matches = [c for c, _ in candidates_with_scores[:top_k]]
    
    if return_metadata:
        return top_matches
    return [match['document'] for match in top_matches]
