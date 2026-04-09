Hệ Thống Tìm Kiếm Pháp Luật Việt Nam Thông Minh
Dự án này xây dựng một công cụ tra cứu văn bản pháp luật sử dụng kiến trúc Two-stage Retrieval (Truy hồi hai tầng), kết hợp sức mạnh của tìm kiếm ngữ nghĩa (Dense) và tìm kiếm từ khóa (Sparse/BM25).

Tính năng chính
    Hybrid Search: Kết hợp Bi-Encoder (Vietnamese Bi-Encoder) và BM25 bằng thuật toán RRF (Reciprocal Rank Fusion).

    Re-ranking: Sử dụng Cross-Encoder để tối ưu hóa độ chính xác của top kết quả.

    Metadata Extraction: Tự động trích xuất tên luật, số điều, số khoản từ văn bản pháp quy.

    Deduplication: Lọc trùng lặp thông minh dựa trên định danh Điều/Luật.

    Evaluation: Module đánh giá các chỉ số Recall@K, MRR và Latency.

Công nghệ sử dụng
Ngôn ngữ: Python.
Cơ sở dữ liệu Vector: Qdrant (chạy trên Docker).
Mô hình AI:
    Dense: bkai-foundation-models/vietnamese-bi-encoder.
    Sparse: Qdrant/bm25 (via FastEmbed).
    Reranker: cross-encoder/ms-marco-MiniLM-L-6-v2.
Giao diện: Streamlit.

Môi trường triển khai
    Hệ điều hành: Windows/Linux/MacOS.
    Trình quản lý gói: pip (Python Package Index).
    Môi trường ảo: Bắt buộc sử dụng venv hoặc conda để cô lập các phụ thuộc (Dependencies) của dự án.
    Cơ sở dữ liệu: Docker Container chạy image qdrant/qdrant.

Cấu trúc thư mục

├── data/
│   └── legal_data_final_step2.jsonl  # Dữ liệu sạch sau xử lý
├── src/
│   ├── Dataprepare.py               # Tiền xử lý & Chunking dữ liệu
│   ├── QDRANT.py                    # Khởi tạo DB & Index dữ liệu
│   ├── tang1_tang2.py               # Logic tìm kiếm 2 tầng (Core)
│   ├── giaodien.py                  # Giao diện người dùng Streamlit
│   └── evalute.py                   # Đánh giá hiệu năng hệ thống
├── requirements.txt                 # Danh sách thư viện cần thiết
└── README.md


Hướng dẫn cài đặt & Chạy
Bước 1: Khởi động Qdrant (Docker)
Mở terminal và chạy lệnh để khởi động database:

Khởi tạo môi trường ảo

Bash
docker run -p 6333:6333 qdrant/qdrant
Bước 2: Cài đặt thư viện
Bash
pip install -r requirements.txt
Bước 3: Tiền xử lý và Đẩy dữ liệu vào DB
Chạy file xử lý dữ liệu để tạo file .jsonl sạch:
Bash
python src/Dataprepare.py
Thực hiện index dữ liệu vào Qdrant:
Bash
python src/QDRANT.py

(sau bước này có thể chạy file tang1_tang2.py để chạy trên terminal.  python src/tang1_tang2.py)

Bước 4: Chạy ứng dụng
Khởi chạy giao diện tra cứu:

Bash
streamlit run src/giaodien.py
Bước 5: Đánh giá (Tùy chọn)
Chạy script để kiểm tra các chỉ số Recall và MRR:

Bash
python src/evalute.py
Chỉ số hiệu năng
Hệ thống được đánh giá dựa trên:
    Recall@K: Tỉ lệ kết quả đúng nằm trong top K.
    MRR (Mean Reciprocal Rank): Chất lượng xếp hạng của kết quả.
    Latency: Thời gian phản hồi trung bình trên mỗi câu hỏi (ms).

👥 Thành viên thực hiện
Trần Duy Anh
Hoàng Tuấn Anh