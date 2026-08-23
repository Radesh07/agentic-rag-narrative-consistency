"""
Pathway VectorStore Server for RAG
Uses Pathway's VectorStoreServer with proper chunking.
"""
import pathway as pw
from pathway.xpacks.llm.embedders import SentenceTransformerEmbedder
from pathway.xpacks.llm.vector_store import VectorStoreServer
import os
from typing import Any

# Configuration
BOOKS_DIR = os.path.abspath("Books")
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
HOST = "127.0.0.1"
PORT = 8765


def run_server():
    print(f"Starting Pathway VectorStore Server...")
    print(f"Reading from: {BOOKS_DIR}")
    
    # 1. Input Connector (Binary mode)
    documents = pw.io.fs.read(
        BOOKS_DIR,
        format="binary",
        mode="streaming",
        with_metadata=True
    )

    # 2. Transform: Decode and Chunk using Pathway UDF
    @pw.udf
    def fast_chunk(data: bytes, path: Any) -> list[tuple[str, str, bytes]]:
        path = str(path)
        try:
            text = data.decode("utf-8")
        except Exception:
            return []
            
        # Simple paragraph-based chunking
        chunks = []
        current_chunk = []
        current_len = 0
        
        # Split by double newline to get paragraphs
        paragraphs = text.replace('\r\n', '\n').split('\n\n')
        
        for p in paragraphs:
            p = p.strip()
            if not p: continue
            
            # Skip Gutenberg headers/footers
            if "PROJECT GUTENBERG" in p.upper(): continue
            
            current_chunk.append(p)
            current_len += len(p)
            
            # Chunk size ~2000 chars
            if current_len > 2000:
                chunk_text = "\n\n".join(current_chunk)
                chunks.append((path, chunk_text, chunk_text.encode('utf-8')))
                current_chunk = []
                current_len = 0
                
        if current_chunk:
            chunk_text = "\n\n".join(current_chunk)
            chunks.append((path, chunk_text, chunk_text.encode('utf-8')))
            
        return chunks

    # Apply transformation with Pathway's flatten
    chunked_documents = documents.select(
        chunks=fast_chunk(pw.this.data, pw.this._metadata["path"])
    ).flatten(pw.this.chunks).select(
        path=pw.this.chunks[0],
        text=pw.this.chunks[1],
        data=pw.this.chunks[2]
    )

    # 3. VectorStoreServer with SentenceTransformer embedder
    embedder = SentenceTransformerEmbedder(model=EMBEDDING_MODEL)
    
    server = VectorStoreServer(
        chunked_documents,
        embedder=embedder,
        parser=None,   # Already processed
        splitter=None  # Already chunked
    )
    
    print(f"\n{'='*60}")
    print(f"Pathway VectorStore Server starting on {HOST}:{PORT}")
    print("="*60)
    print("\nEndpoints:")
    print(f"  POST http://{HOST}:{PORT}/v1/retrieve")
    print("\nExample query:")
    print('''  curl -X POST http://127.0.0.1:8765/v1/retrieve \\
       -H "Content-Type: application/json" \\
       -d '{"query": "Noirtier", "k": 5}' ''')
    print("\n" + "="*60)
    
    server.run_server(
        host=HOST, 
        port=PORT, 
        threaded=True,
        with_cache=True
    )


if __name__ == "__main__":
    if not os.path.exists(BOOKS_DIR):
        os.makedirs(BOOKS_DIR)
        print(f"Created {BOOKS_DIR}. Please add .txt files there.")
    
    run_server()
