import os
import math
import hashlib
from typing import List, Dict, Any
import chromadb
from chromadb.api.types import Documents, EmbeddingFunction, Embeddings
from app.config import settings
from app.utils.logger import get_logger

logger = get_logger("app.db.vector_store")

class LocalBilingualEmbeddingFunction(EmbeddingFunction):
    """
    High-performance, zero-latency local embedding function for Hindi (Devanagari)
    and English administrative text. Uses character n-grams and subword token hashing
    with L2 normalization. Eliminates external ONNX network download freezes.
    """
    def __init__(self, dim: int = 128):
        self.dim = dim

    def name(self) -> str:
        return "local_bilingual_embedding"

    def __call__(self, input: Documents) -> Embeddings:
        embeddings: List[List[float]] = []
        for text in input:
            vec = [0.0] * self.dim
            if not text:
                embeddings.append(vec)
                continue

            # Tokenize into words and 3-char n-grams (effective for Devanagari roots)
            tokens = text.lower().split()
            for token in tokens:
                # Word hash
                h = int(hashlib.md5(token.encode("utf-8")).hexdigest(), 16) % self.dim
                vec[h] += 1.0
                # Tri-gram subwords
                if len(token) >= 3:
                    for i in range(len(token) - 2):
                        sub = token[i:i+3]
                        h_sub = int(hashlib.md5(sub.encode("utf-8")).hexdigest(), 16) % self.dim
                        vec[h_sub] += 0.5

            # L2 Normalize vector
            norm = math.sqrt(sum(x * x for x in vec))
            if norm > 0:
                vec = [x / norm for x in vec]

            embeddings.append(vec)
        return embeddings

class PolicyVectorStore:
    def __init__(self):
        self.persist_directory = settings.CHROMA_PERSIST_DIRECTORY
        os.makedirs(self.persist_directory, exist_ok=True)
        
        # Initialize Persistent Chroma Client with custom embedding function
        self.client = chromadb.PersistentClient(path=self.persist_directory)
        self.embedding_fn = LocalBilingualEmbeddingFunction(dim=128)
        self.collection_name = "gov_circulars_policies_v2"
        self.collection = self.client.get_or_create_collection(
            name=self.collection_name,
            embedding_function=self.embedding_fn,
            metadata={"hnsw:space": "cosine", "description": "Hindi and bilingual government circulars repository"}
        )
        self.seed_baseline_policies_if_empty()

    def add_document(self, doc_id: str, text: str, metadata: Dict[str, Any]):
        """
        Chunks and indexes document text into ChromaDB vector store.
        """
        if not text or not text.strip():
            return

        chunks = [c.strip() for c in text.split("\n\n") if len(c.strip()) > 30]
        if not chunks:
            chunks = [text]

        ids = [f"{doc_id}_chunk_{i}" for i in range(len(chunks))]
        documents = chunks
        metadatas = [{
            "doc_id": doc_id,
            "chunk_index": i,
            "document_type": str(metadata.get("document_type", "Circular")),
            "reference_number": str(metadata.get("reference_number", "N/A")),
            "issuing_authority": str(metadata.get("issuing_authority", "N/A")),
            "date_of_issue": str(metadata.get("date_of_issue", "N/A")),
            "subject": str(metadata.get("subject", ""))[:200]
        } for i in range(len(chunks))]

        self.collection.upsert(
            ids=ids,
            documents=documents,
            metadatas=metadatas
        )

    def query_similar_policies(self, query_text: str, n_results: int = 4) -> List[Dict[str, Any]]:
        """
        Retrieves top-k semantically relevant historical circulars.
        """
        if not query_text or not query_text.strip():
            return []

        try:
            total_count = self.collection.count()
            if total_count == 0:
                return []

            results = self.collection.query(
                query_texts=[query_text],
                n_results=min(n_results, total_count)
            )
            
            matched = []
            if results and "documents" in results and results["documents"]:
                for i in range(len(results["documents"][0])):
                    doc = results["documents"][0][i]
                    meta = results["metadatas"][0][i] if "metadatas" in results else {}
                    distance = results["distances"][0][i] if "distances" in results and results["distances"] else 0.5
                    similarity = round(max(0.0, 1.0 - distance), 3)
                    matched.append({
                        "text": doc,
                        "metadata": meta,
                        "similarity_score": similarity
                    })
            return matched
        except Exception as e:
            logger.error("Error querying vector store: %s", e)
            return []

    def seed_baseline_policies_if_empty(self):
        """
        Pre-populates baseline historical Hindi government orders for cross-referencing.
        """
        try:
            if self.collection.count() > 0:
                return

            baseline_records = [
                {
                    "id": "HIST_GOV_ORD_2023_01",
                    "text": "शासनादेश संख्या 12/2023/वित्त-नियम-4: समस्त सरकारी विभागों में रु 5 लाख से अधिक की सामग्री खरीद हेतु अनिवार्य रूप से GeM (Government e-Marketplace) पोर्टल का उपयोग किया जाएगा। ऑफ़लाइन कोटेशन पूर्णतः प्रतिबंधित है।",
                    "metadata": {
                        "doc_id": "HIST_GOV_ORD_2023_01",
                        "reference_number": "12/2023/वित्त-नियम-4",
                        "issuing_authority": "वित्त विभाग, उत्तर प्रदेश शासन",
                        "document_type": "शासनादेश / Government Order",
                        "date_of_issue": "10 मार्च 2023",
                        "subject": "सरकारी क्रय में GeM पोर्टल की अनिवार्यता एवं 5 लाख सीमा"
                    }
                },
                {
                    "id": "HIST_GOV_ORD_2024_02",
                    "text": "परिपत्र संख्या 45/2024/कार्मिक-2: राज्य कर्मचारियों की वार्षिक गोपनीय प्रविष्टि (ACR) प्रत्येक वित्तीय वर्ष की 30 अप्रैल तक ऑनलाइन पोर्टल 'मानव संपदा' पर दर्ज की जानी अनिवार्य होगी। विलंब होने पर प्रतिकूल प्रविष्टि मानी जाएगी।",
                    "metadata": {
                        "doc_id": "HIST_GOV_ORD_2024_02",
                        "reference_number": "45/2024/कार्मिक-2",
                        "issuing_authority": "कार्मिक एवं प्रशासनिक सुधार विभाग",
                        "document_type": "परिपत्र / Circular",
                        "date_of_issue": "15 जनवरी 2024",
                        "subject": "मानव संपदा पोर्टल पर ऑनलाइन ACR प्रविष्टि की समय-सीमा"
                    }
                },
                {
                    "id": "HIST_GOV_ORD_2024_03",
                    "text": "कार्यालय ज्ञाप संख्या 88/2024/गृह-गोपन: शासकीय गोपनीय अभिलेखों का डिजिटलीकरण एवं क्लाउड स्टोरेज राष्ट्रीय सूचना विज्ञान केंद्र (NIC) के सुरक्षित सर्वर पर ही किया जाएगा। किसी भी निजी क्लाउड प्रदाता का उपयोग सुरक्षा नियमों का उल्लंघन माना जाएगा।",
                    "metadata": {
                        "doc_id": "HIST_GOV_ORD_2024_03",
                        "reference_number": "88/2024/गृह-गोपन",
                        "issuing_authority": "गृह विभाग, शासन",
                        "document_type": "कार्यालय ज्ञाप / OM",
                        "date_of_issue": "05 अगस्त 2024",
                        "subject": "शासकीय अभिलेखों का सुरक्षित NIC क्लाउड पर डिजिटलीकरण"
                    }
                }
            ]

            for record in baseline_records:
                self.collection.add(
                    ids=[record["id"]],
                    documents=[record["text"]],
                    metadatas=[record["metadata"]]
                )
        except Exception as e:
            logger.error("Error seeding baseline policies: %s", e)

vector_store_instance = PolicyVectorStore()
