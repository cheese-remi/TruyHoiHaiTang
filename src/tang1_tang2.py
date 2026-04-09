from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed.sparse import SparseTextEmbedding

# 1. KHỞI TẠO CÁC "NHÂN VIÊN"
client = QdrantClient("localhost", port=6333)
dense_model = SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder')
sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25") 
reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')

COLLECTION_NAME = "legal_search_v3"

def hybrid_search(query, top_k=50): # top_k ở đây là số lượng ĐIỀU LUẬT cuối cùng muốn hiển thị
    # A. Tạo Vector ngữ nghĩa (Dense)
    query_dense_vector = dense_model.encode(query).tolist()
    
    # B. Tạo Vector từ khóa (Sparse/BM25)
    query_sparse_vector = list(sparse_model.query_embed(query))[0]

    # C. TRUY VẤN LAI + RRF (Lấy số lượng lớn ứng viên để gộp)
    search_results = client.query_points(
        collection_name=COLLECTION_NAME,
        prefetch=[
            models.Prefetch(query=query_dense_vector, using="dense", limit=100), # Tăng giới hạn để sau khi lọc trùng vẫn đủ top_k
            models.Prefetch(
                query=models.SparseVector(
                    indices=query_sparse_vector.indices.tolist(), 
                    values=query_sparse_vector.values.tolist()
                ), 
                using="sparse", 
                limit=100
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=100,
        with_payload=True
    ).points

    # D. TÁI XẾP HẠNG (RERANK)
    passages = [res.payload['context'] for res in search_results]
    rerank_scores = reranker.predict([[query, p] for p in passages])
    
    for i, res in enumerate(search_results):
        res.payload['final_score'] = float(rerank_scores[i])
    
    # Sắp xếp lại theo điểm của Reranker
    search_results.sort(key=lambda x: x.payload['final_score'], reverse=True)

    # ========================================================
    # BƯỚC MỚI: DEDUPLICATION (LOẠI TRÙNG)
    # ========================================================
    unique_results = []
    seen_identifiers = set()

    for res in search_results:
        metadata = res.payload['metadata']
        # Tạo ID duy nhất: Tên luật + Số điều
        # Ví dụ: "Luật Địa chất_5"
        identifier = f"{metadata['doc_name']}_{metadata['legal_entities']['dieu']}"
        
        if identifier not in seen_identifiers:
            unique_results.append(res)
            seen_identifiers.add(identifier)
        
        # Nếu đã đủ số lượng top_k điều luật duy nhất thì dừng
        if len(unique_results) >= top_k:
            break
            
    return unique_results

# ===== PHẦN HIỂN THỊ =====
if __name__ == "__main__":
    print("\n--- HỆ THỐNG TÌM KIẾM PHÁP LUẬT ---")
    print("Gõ 'exit' hoặc 'thoát' để dừng chương trình.\n")
    
    while True:
        # Nhập từ bàn phím
        query = input("Nhập câu hỏi tìm kiếm: ")
        
        # Điều kiện thoát vòng lặp
        if query.lower() in ['exit', 'thoát', 'quit']:
            print("Đã thoát chương trình tìm kiếm.")
            break
            
        # Bỏ qua nếu người dùng chỉ nhấn Enter mà không nhập gì
        if not query.strip():
            continue
            
        print(f"\nĐang tìm kiếm cho: '{query}'...")
        
        # Gọi hàm tìm kiếm
        results = hybrid_search(query, top_k=50)

        print("=" * 60)
        if not results:
            print("Không tìm thấy kết quả phù hợp.")
        else:
            for i, res in enumerate(results):
                p = res.payload
                print(f"HẠNG {i+1} | Rerank Score: {p['final_score']:.4f}")
                print(f" {p['metadata']['doc_name']}")
                print(f" Điều {p['metadata']['legal_entities']['dieu']}")
                print(f" {p['context'][:250]}...")
                print("-" * 60)
        print("\n") # In thêm dòng trống cho dễ nhìn giữa các lần tìm kiếm