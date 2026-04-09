import json
import torch
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer
from fastembed.sparse import SparseTextEmbedding
from tqdm import tqdm
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "legal_data_final_step2.jsonl"

# 1. KẾT NỐI & CẤU HÌNH
device = 'cuda' if torch.cuda.is_available() else 'cpu'
client = QdrantClient("localhost", port=6333)

# Load model với device cụ thể
model = SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder', device=device)
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")

COLLECTION_NAME = "legal_search_v3"

# 2. KHỞI TẠO COLLECTION & PAYLOAD INDEX
def init_collection():
    try:
        client.delete_collection(COLLECTION_NAME)
    except:
        pass

    client.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config={
            "dense": models.VectorParams(size=768, distance=models.Distance.COSINE)
        },
        sparse_vectors_config={
            "sparse": models.SparseVectorParams()
        }
    )

    # --- ĐÂY LÀ PHẦN QUAN TRỌNG: Tạo Index cho Metadata ---
    # Index trường 'luat' để lọc nhanh theo tên luật
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="metadata.legal_entities.luat",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    # Index trường 'dieu' để phục vụ Deduplication
    client.create_payload_index(
        collection_name=COLLECTION_NAME,
        field_name="metadata.legal_entities.dieu",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )

    print(f" Đã khởi tạo Collection & Payload Indexes: {COLLECTION_NAME}")

# 3. ĐẨY DỮ LIỆU (UPSERT)
def index_data(file_path):
    with open(file_path, 'r', encoding='utf-8') as f:
        lines = f.readlines()

    batch_size = 64 # Tăng lên 64 nếu dùng GPU
    for i in tqdm(range(0, len(lines), batch_size), desc="Indexing"):
        batch_lines = lines[i : i + batch_size]
        batch_data = [json.loads(line) for line in batch_lines]
        
        # CHIẾN THUẬT: Embed cả Question và một phần Context để tăng độ phủ
        texts_to_embed = [f"{d['clean_question']} {d['context'][:200]}" for d in batch_data]
        
        dense_vectors = model.encode(texts_to_embed, batch_size=batch_size).tolist()
        sparse_vectors = list(sparse_model.query_embed(texts_to_embed))
        
        points = []
        for j, data in enumerate(batch_data):
            points.append(models.PointStruct(
                id=data['id'],
                vector={
                    "dense": dense_vectors[j],
                    "sparse": models.SparseVector(
                        indices=sparse_vectors[j].indices.tolist(),
                        values=sparse_vectors[j].values.tolist()
                    )
                },
                payload={
                    "raw_question": data['raw_question'],
                    "answer": data['answer'],
                    "context": data['context'],
                    "metadata": data['metadata']
                }
            ))
        
        client.upsert(collection_name=COLLECTION_NAME, points=points)

if __name__ == "__main__":
    init_collection()
    index_data("data_file")