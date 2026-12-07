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
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.embedder = SentenceTransformer(
            embedding_model_name, cache_folder="./models"
        )
        self.chroma_client = chromadb.PersistentClient(path=vector_db_path)
        self.collection = self.chroma_client.get_collection(name=collection_name)
        self.chat_memory: List[Dict[str, str]] = []

    def retrieve(
        self,
        query: str,
        top_k: int = 3,
        company_filter: Optional[str] = None,
    ) -> List[Dict[str, object]]:
        query_embedding = self.embedder.encode(
            [query], normalize_embeddings=True
        ).tolist()

        where_clause = None
        if company_filter and company_filter != "All":
            where_clause = {"company": company_filter}

        results = self.collection.query(
            query_embeddings=query_embedding,
            n_results=top_k,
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
        all_items = self.collection.get(include=["metadatas"])
        companies = sorted(
            {
                m.get("company", "Unknown")
                for m in all_items.get("metadatas", [])
                if m.get("company")
            }
        )
        return ["All"] + companies

    def update_memory(self, query: str, response: str, max_turns: int = 3):
        self.chat_memory.append({"user": query, "assistant": response})
        if len(self.chat_memory) > max_turns:
            self.chat_memory = self.chat_memory[-max_turns:]


if __name__ == "__main__":
    retriever = FinancialRetriever()
    sample_q = "What is the FY2018 capital expenditure amount for 3M?"
    hits = retriever.retrieve(sample_q, top_k=2)
    print(f"[INFO] Available companies: {len(retriever.get_available_companies()) - 1}")
    for i, h in enumerate(hits, 1):
        print(f"Rank {i} | Score: {h['similarity_score']} | Doc: {h['metadata'].get('doc_name')}")
