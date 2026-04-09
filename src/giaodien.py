import streamlit as st
from qdrant_client import QdrantClient
from qdrant_client.http import models
from sentence_transformers import SentenceTransformer, CrossEncoder
from fastembed.sparse import SparseTextEmbedding
import time

# --- CẤU HÌNH TRANG ---
st.set_page_config(page_title="Hệ thống Pháp luật 2 Tầng", layout="wide", page_icon="⚖️")
st.title("Hệ thống Tìm kiếm Pháp luật")
st.markdown("---")

# --- KHỞI TẠO CACHED MODELS ---
@st.cache_resource
def load_models():
    client = QdrantClient("localhost", port=6333)
    dense_model = SentenceTransformer('bkai-foundation-models/vietnamese-bi-encoder')
    sparse_model = SparseTextEmbedding(model_name="Qdrant/bm25")
    reranker = CrossEncoder('cross-encoder/ms-marco-MiniLM-L-6-v2')
    return client, dense_model, sparse_model, reranker

client, dense_model, sparse_model, reranker = load_models()

# --- LOGIC TÌM KIẾM ---
def search_engine(query, top_k=20): 
    start_time = time.perf_counter()
    
    # 1. Tạo vectors
    query_dense = dense_model.encode(query).tolist()
    query_sparse = list(sparse_model.query_embed(query))[0]

    # 2. Hybrid Recall (Tầng 1) - Lấy 100 ứng viên từ mỗi bên
    results = client.query_points(
        collection_name="legal_search_v3",
        prefetch=[
            models.Prefetch(query=query_dense, using="dense", limit=100),
            models.Prefetch(
                query=models.SparseVector(
                    indices=query_sparse.indices.tolist(), 
                    values=query_sparse.values.tolist()
                ), 
                using="sparse", limit=100
            ),
        ],
        query=models.FusionQuery(fusion=models.Fusion.RRF),
        limit=100, with_payload=True
    ).points

    if not results: return [], 0
    
    # 3. Rerank (Tầng 2) - Cross-Encoder đánh giá chi tiết
    passages = [res.payload['context'] for res in results]
    scores = reranker.predict([[query, p] for p in passages])
    for i, res in enumerate(results):
        res.payload['final_score'] = float(scores[i])
    results.sort(key=lambda x: x.payload['final_score'], reverse=True)

    # 4. Lọc trùng (Deduplication) dựa trên 50 ký tự đầu của context
    unique_results = []
    seen_content = set()
    for res in results:
        content_key = res.payload['context'][:50].strip().lower()
        if content_key not in seen_content:
            unique_results.append(res)
            seen_content.add(content_key)
        if len(unique_results) >= top_k: break
    
    end_time = time.perf_counter()
    latency = (end_time - start_time) * 1000
    return unique_results, latency

# --- GIAO DIỆN CHÍNH ---
query = st.text_input("Nhập câu hỏi của bạn:", placeholder="Ví dụ: Hội nhập quốc tế về địa chất là gì?")

if query:
    with st.spinner("Đang phân tích và truy hồi dữ liệu..."):
        results, latency = search_engine(query)
    
    if results:
        st.success(f"Tìm thấy {len(results)} kết quả phù hợp nhất trong {latency:.2f} ms")
        
        for i, res in enumerate(results):
            p = res.payload
            # Hiển thị kết quả dưới dạng thẻ Expander
            with st.expander(f"HẠNG {i+1}: {p['metadata']['doc_name']} (Độ liên quan: {p['final_score']:.2f})", expanded=(i==0)):
                st.subheader(f"Điều {p['metadata']['legal_entities']['dieu']}")
                st.write(f"**Nội dung:** {p['context']}")
                st.markdown("---")
                st.write("**Câu trả lời tóm tắt:**")
                st.write(p['answer'])
    else:
        st.warning("Không tìm thấy kết quả nào liên quan đến câu hỏi của bạn.")

# --- FOOTER ---
st.markdown("---")
st.caption("Đồ án môn học Truy hồi thông tin - Sinh viên: Trần Duy Anh, Hoàng Tuấn Anh")