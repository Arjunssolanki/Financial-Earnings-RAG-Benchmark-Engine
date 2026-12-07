import os
from typing import List, Dict, Optional
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_HOME"] = os.path.abspath("./models")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.abspath("./models")

import chromadb
from sentence_transformers import SentenceTransformer


class FinancialRetriever:
    def __init__(
        self,
        vector_db_path: str = "./vector_db",
        collection_name: str = "financebench_sec_filings",
        pdf_collection_name: str = "uploaded_financial_pdfs",
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.embedder = SentenceTransformer(
            embedding_model_name, cache_folder="./models"
        )
        self.chroma_client = chromadb.PersistentClient(path=vector_db_path)
        self.default_collection_name = collection_name
        self.pdf_collection_name = pdf_collection_name
        self.chat_memory: List[Dict[str, str]] = []

    def _get_target_collection(self, source_type: str = "financebench"):
        target_name = (
            self.pdf_collection_name
            if source_type == "uploaded_pdf"
            else self.default_collection_name
        )
        return self.chroma_client.get_or_create_collection(
            name=target_name,
            metadata={"hnsw:space": "cosine"},
        )

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        company_filter: Optional[str] = None,
        source_type: str = "financebench",
        doc_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        collection = self._get_target_collection(source_type)
        if collection.count() == 0:
            return []

        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        where_clause = None
        if source_type == "financebench" and company_filter and company_filter != "All":
            where_clause = {"company": company_filter}
        elif source_type == "uploaded_pdf" and doc_filter and doc_filter != "All":
            where_clause = {"doc_name": doc_filter}

        results = collection.query(
            query_embeddings=query_embedding,
            n_results=min(top_k, collection.count()),
            where=where_clause,
            include=["documents", "metadatas", "distances"],
        )

        retrieved_chunks = []
        if results and results.get("ids") and results["ids"][0]:
            for idx in range(len(results["ids"][0])):
                distance = results["distances"][0][idx]
                similarity_score = round(1.0 - float(distance), 4)
                retrieved_chunks.append(
                    {
                        "chunk_id": results["ids"][0][idx],
                        "text": results["documents"][0][idx],
                        "metadata": results["metadatas"][0][idx],
                        "similarity_score": similarity_score,
                    }
                )

        return retrieved_chunks

    def get_available_companies(self) -> List[str]:
        collection = self._get_target_collection("financebench")
        all_items = collection.get(include=["metadatas"])
        companies = sorted(
            {
                m.get("company", "Unknown")
                for m in all_items.get("metadatas", [])
                if m.get("company")
            }
        )
        return ["All"] + companies

    def get_uploaded_pdfs(self) -> List[str]:
        collection = self._get_target_collection("uploaded_pdf")
        if collection.count() == 0:
            return []
        all_items = collection.get(include=["metadatas"])
        docs = sorted(
            {
                m.get("doc_name", "Unknown")
                for m in all_items.get("metadatas", [])
                if m.get("doc_name")
            }
        )
        return docs

    def update_memory(self, query: str, response: str, max_turns: int = 3):
        self.chat_memory.append({"user": query, "assistant": response})
        if len(self.chat_memory) > max_turns:
            self.chat_memory = self.chat_memory[-max_turns:]


if __name__ == "__main__":
    retriever = FinancialRetriever()
    hits = retriever.retrieve("What is the FY2018 capital expenditure amount for 3M?", top_k=2)
    print(f"[INFO] Available companies: {len(retriever.get_available_companies()) - 1}")
    for i, h in enumerate(hits, 1):
        print(f"Rank {i} | Score: {h['similarity_score']} | Doc: {h['metadata'].get('doc_name')}")
