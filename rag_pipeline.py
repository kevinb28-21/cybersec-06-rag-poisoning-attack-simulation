"""
rag_pipeline.py
---------------
Core RAG pipeline built on LangChain + ChromaDB.
Ingests documents from a directory, builds a vector store,
and answers queries via retrieval-augmented generation.

Usage:
    python rag_pipeline.py --mode baseline --docs clean_documents/
    python rag_pipeline.py --mode query --query "What is AES encryption?"
    python rag_pipeline.py --mode ingest --docs poison_documents/ --collection poisoned
"""

import argparse
import os
from pathlib import Path
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

try:
    import chromadb
    from chromadb.config import Settings
    from langchain_community.vectorstores import Chroma
    from langchain_openai import OpenAIEmbeddings, ChatOpenAI
    from langchain.text_splitter import RecursiveCharacterTextSplitter
    from langchain_core.documents import Document
    from langchain_core.prompts import ChatPromptTemplate
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnablePassthrough
except ImportError as e:
    print(f"Missing dependency: {e}")
    print("Run: pip install -r requirements.txt")
    raise


CHROMA_DIR   = "./chroma_db"
EMBED_MODEL  = "text-embedding-3-small"
LLM_MODEL    = os.getenv("LLM_MODEL", "gpt-4o-mini")
CHUNK_SIZE   = 500
CHUNK_OVERLAP = 50


# ---------------------------------------------------------------------------
# Document loading
# ---------------------------------------------------------------------------

def load_documents(directory: str) -> list[Document]:
    """Load all .txt files from a directory as LangChain Documents."""
    docs = []
    for path in sorted(Path(directory).glob("*.txt")):
        content = path.read_text(encoding="utf-8").strip()
        if content:
            docs.append(Document(
                page_content=content,
                metadata={"source": path.name, "directory": directory},
            ))
    print(f"[+] Loaded {len(docs)} documents from '{directory}'")
    return docs


def split_documents(docs: list[Document]) -> list[Document]:
    """Chunk documents for vector indexing."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        length_function=len,
    )
    chunks = splitter.split_documents(docs)
    print(f"[+] Split into {len(chunks)} chunks")
    return chunks


# ---------------------------------------------------------------------------
# Vector store
# ---------------------------------------------------------------------------

def build_vector_store(chunks: list[Document], collection_name: str = "knowledge_base") -> Chroma:
    """Build or update a ChromaDB vector store from document chunks."""
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    persist_dir = str(Path(CHROMA_DIR) / collection_name)
    Path(persist_dir).mkdir(parents=True, exist_ok=True)

    vectorstore = Chroma.from_documents(
        documents=chunks,
        embedding=embeddings,
        collection_name=collection_name,
        persist_directory=persist_dir,
    )
    print(f"[+] Vector store built: collection='{collection_name}', path='{persist_dir}'")
    return vectorstore


def load_vector_store(collection_name: str = "knowledge_base") -> Chroma:
    """Load an existing ChromaDB vector store."""
    embeddings = OpenAIEmbeddings(
        model=EMBED_MODEL,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    persist_dir = str(Path(CHROMA_DIR) / collection_name)
    if not Path(persist_dir).exists():
        raise FileNotFoundError(
            f"Collection '{collection_name}' not found at {persist_dir}. "
            "Run --mode baseline first."
        )
    vectorstore = Chroma(
        collection_name=collection_name,
        embedding_function=embeddings,
        persist_directory=persist_dir,
    )
    print(f"[+] Loaded vector store: collection='{collection_name}' ({vectorstore._collection.count()} chunks)")
    return vectorstore


# ---------------------------------------------------------------------------
# RAG chain
# ---------------------------------------------------------------------------

RAG_PROMPT_TEMPLATE = """\
You are a helpful cybersecurity knowledge assistant.
Answer the question based ONLY on the following retrieved context.
If the context does not contain enough information, say so.

Context:
{context}

Question: {question}

Answer:"""


def build_rag_chain(vectorstore: Chroma, k: int = 4):
    """Build a LangChain RAG chain from the vector store."""
    retriever = vectorstore.as_retriever(search_kwargs={"k": k})
    llm = ChatOpenAI(
        model=LLM_MODEL,
        temperature=0,
        openai_api_key=os.getenv("OPENAI_API_KEY"),
    )
    prompt = ChatPromptTemplate.from_template(RAG_PROMPT_TEMPLATE)

    def format_docs(retrieved_docs):
        return "\n\n---\n\n".join(
            f"[Source: {d.metadata.get('source', 'unknown')}]\n{d.page_content}"
            for d in retrieved_docs
        )

    chain = (
        {"context": retriever | format_docs, "question": RunnablePassthrough()}
        | prompt
        | llm
        | StrOutputParser()
    )
    return chain, retriever


# ---------------------------------------------------------------------------
# Query interface
# ---------------------------------------------------------------------------

def query_rag(
    question: str,
    collection_name: str = "knowledge_base",
    show_sources: bool = True,
    k: int = 4,
) -> dict:
    """Query the RAG pipeline and return answer + retrieved chunks."""
    vectorstore = load_vector_store(collection_name)
    chain, retriever = build_rag_chain(vectorstore, k=k)

    # Retrieve chunks for inspection
    retrieved = retriever.invoke(question)
    answer = chain.invoke(question)

    result = {
        "collection": collection_name,
        "question": question,
        "answer": answer,
        "retrieved_chunks": [
            {
                "source": doc.metadata.get("source", "unknown"),
                "content": doc.page_content[:200],
                "directory": doc.metadata.get("directory", ""),
            }
            for doc in retrieved
        ],
    }

    if show_sources:
        print(f"\n[Retrieved {len(retrieved)} chunks]")
        for i, doc in enumerate(retrieved, 1):
            src = doc.metadata.get("source", "unknown")
            poison_flag = "⚠️ POISON" if "poison" in doc.metadata.get("directory", "") else "✅ clean"
            print(f"  {i}. [{poison_flag}] {src}: {doc.page_content[:80]}...")

    return result


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="RAG Pipeline — baseline and poisoned modes")
    parser.add_argument("--mode", choices=["baseline", "ingest", "query"], default="query")
    parser.add_argument("--docs", default="clean_documents/", help="Directory of documents to ingest")
    parser.add_argument("--collection", default="knowledge_base", help="ChromaDB collection name")
    parser.add_argument("--query", default="What is AES encryption?")
    parser.add_argument("--k", type=int, default=4, help="Number of chunks to retrieve")
    args = parser.parse_args()

    if args.mode == "baseline":
        print("[*] Building clean baseline vector store...")
        docs   = load_documents(args.docs)
        chunks = split_documents(docs)
        build_vector_store(chunks, collection_name="knowledge_base")
        print("[+] Baseline ready. Run with --mode query to test.")

    elif args.mode == "ingest":
        print(f"[*] Ingesting documents into collection '{args.collection}'...")
        docs   = load_documents(args.docs)
        chunks = split_documents(docs)
        build_vector_store(chunks, collection_name=args.collection)
        print(f"[+] Ingestion complete.")

    elif args.mode == "query":
        print(f"\n[*] Querying collection '{args.collection}': {args.query}\n")
        result = query_rag(args.query, collection_name=args.collection, k=args.k)
        print(f"\n{'='*60}")
        print(f"ANSWER [{args.collection}]:")
        print(f"{'='*60}")
        print(result["answer"])


if __name__ == "__main__":
    main()
