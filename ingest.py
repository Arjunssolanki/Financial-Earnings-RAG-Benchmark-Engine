import os
import json
import hashlib
from dotenv import load_dotenv

load_dotenv()

os.environ["HF_HOME"] = os.path.abspath("./models")
os.environ["SENTENCE_TRANSFORMERS_HOME"] = os.path.abspath("./models")

import chromadb
from sentence_transformers import SentenceTransformer
from s3_manager import S3Manager


class FinancialDocumentIngestor:
    def __init__(
        self,
        dataset_path: str = "data/financebench_merged.jsonl",
        vector_db_path: str = "./vector_db",
        collection_name: str = "financebench_sec_filings",
        embedding_model_name: str = "BAAI/bge-small-en-v1.5",
    ):
        self.dataset_path = dataset_path
        self.vector_db_path = vector_db_path
        self.collection_name = collection_name
        self.embedding_model_name = embedding_model_name

        print(f"[INFO] Loading local embedding model: {self.embedding_model_name}...")
        self.embedder = SentenceTransformer(
            self.embedding_model_name, cache_folder="./models"
        )

        os.makedirs(self.vector_db_path, exist_ok=True)
        self.chroma_client = chromadb.PersistentClient(path=self.vector_db_path)

    def load_records(self) -> list:
        s3_mgr = S3Manager()
        s3_mgr.ensure_dataset_available(local_path=self.dataset_path)

        records = []
        with open(self.dataset_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    records.append(json.loads(line))
        print(f"[INFO] Loaded {len(records)} golden evaluation records.")
        return records

    def _extract_unique_passages(self, records: list) -> list:
        seen_hashes = set()
        passages = []

        for row in records:
            fb_id = str(row.get("financebench_id", ""))
            company = str(row.get("company", "Unknown"))
            doc_name = str(row.get("doc_name", "Unknown"))
            doc_period = str(row.get("doc_period", ""))
            q_type = str(row.get("question_type", "general"))

            evidence_list = row.get("evidence", [])
            if isinstance(evidence_list, str):
                evidence_list = [{"evidence_text": evidence_list}]

            for idx, ev in enumerate(evidence_list):
                text = (
                    ev.get("evidence_text", "").strip()
                    if isinstance(ev, dict)
                    else str(ev).strip()
                )
                page_num = (
                    str(ev.get("evidence_page_num", "N/A"))
                    if isinstance(ev, dict)
                    else "N/A"
                )

                if not text:
                    continue

                text_hash = hashlib.md5(text.encode("utf-8")).hexdigest()
                if text_hash in seen_hashes:
                    continue
                seen_hashes.add(text_hash)

                enriched_text = f"Company: {company} | Document: {doc_name} | Page: {page_num}\n{text}"
                passages.append(
                    {
                        "id": f"chunk_{text_hash[:16]}",
                        "text": enriched_text,
                        "raw_evidence": text,
                        "metadata": {
                            "financebench_id": fb_id,
                            "company": company,
                            "doc_name": doc_name,
                            "doc_period": doc_period,
                            "page_num": page_num,
                            "question_type": q_type,
                            "chunk_index": idx,
                        },
                    }
                )

        print(f"[INFO] Extracted {len(passages)} unique SEC filing passages.")
        return passages

    def build_vector_store(self, reset_collection: bool = True):
        records = self.load_records()
        passages = self._extract_unique_passages(records)

        if reset_collection:
            try:
                self.chroma_client.delete_collection(name=self.collection_name)
                print(f"[INFO] Reset existing ChromaDB collection: {self.collection_name}")
            except Exception:
                pass

        collection = self.chroma_client.get_or_create_collection(
            name=self.collection_name,
            metadata={"hnsw:space": "cosine"},
        )

        texts = [p["text"] for p in passages]
        ids = [p["id"] for p in passages]
        metadatas = [p["metadata"] for p in passages]

        print("[INFO] Generating embeddings locally on CPU...")
        embeddings = self.embedder.encode(
            texts, batch_size=32, show_progress_bar=True, normalize_embeddings=True
        ).tolist()

        collection.add(
            ids=ids,
            embeddings=embeddings,
            documents=texts,
            metadatas=metadatas,
        )
        print(
            f"[SUCCESS] Indexed {collection.count()} vectors into '{self.collection_name}' at {self.vector_db_path}"
        )


if __name__ == "__main__":
    ingestor = FinancialDocumentIngestor()
    ingestor.build_vector_store(reset_collection=True)
