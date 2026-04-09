import time
import json
import numpy as np
from tqdm import tqdm
from pathlib import Path
# Import lại hàm hybrid_search từ file search của bạn
# Giả sử file search của bạn tên là search_logic.py
from tang1_tang2 import hybrid_search 

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_FILE = BASE_DIR / "data" / "legal_data_final_step2.jsonl"

def evaluate_legal_ir(test_file, num_samples=100, top_k_values=[1, 5, 10]):
    """
    test_file: Đường dẫn file jsonl đã xử lý ở Bước 2
    num_samples: Số lượng mẫu muốn đánh giá (thử 100-200 mẫu )
    """
    
    # 1. Tải dữ liệu test
    with open(test_file, 'r', encoding='utf-8') as f:
        all_data = [json.loads(line) for line in f]
    
    # Chọn ngẫu nhiên hoặc lấy N mẫu đầu tiên để test
    test_samples = all_data[:num_samples]
    
    metrics = {f"recall@{k}": [] for k in top_k_values}
    rr_scores = [] # Để tính MRR
    latencies = [] # Để tính Latency

    print(f" Đang bắt đầu đánh giá trên {num_samples} câu hỏi...")

    for item in tqdm(test_samples):
        query = item['raw_question']
        # Ground Truth: Cặp định danh đúng (Tên luật + Số điều)
        target_law = item['metadata']['doc_name']
        target_dieu = item['metadata']['legal_entities']['dieu']
        target_id = f"{target_law}_{target_dieu}"

        # 2. Thực hiện truy vấn và đo thời gian
        start_time = time.time()
        search_results = hybrid_search(query, top_k=max(top_k_values))
        end_time = time.time()
        
        latencies.append((end_time - start_time) * 1000) # Đổi sang ms

        # 3. Kiểm tra thứ hạng của kết quả đúng
        found_rank = -1
        for rank, res in enumerate(search_results):
            res_meta = res.payload['metadata']
            res_id = f"{res_meta['doc_name']}_{res_meta['legal_entities']['dieu']}"
            
            if res_id == target_id:
                found_rank = rank + 1 # Hạng bắt đầu từ 1
                break

        # 4. Tính toán Recall@K
        for k in top_k_values:
            if 0 < found_rank <= k:
                metrics[f"recall@{k}"].append(1)
            else:
                metrics[f"recall@{k}"].append(0)

        # 5. Tính Reciprocal Rank cho MRR
        if found_rank > 0:
            rr_scores.append(1.0 / found_rank)
        else:
            rr_scores.append(0)

    # --- TỔNG HỢP KẾT QUẢ ---
    print("\n" + "="*40)
    print(" KẾT QUẢ ĐÁNH GIÁ HỆ THỐNG")
    print("="*40)
    
    for k in top_k_values:
        recall_score = np.mean(metrics[f"recall@{k}"]) * 100
        print(f" Recall@{k}: {recall_score:.2f}%")
        
    mrr_score = np.mean(rr_scores)
    print(f" MRR: {mrr_score:.4f}")
    
    avg_latency = np.mean(latencies)
    print(f" Latency trung bình: {avg_latency:.2f} ms/query")
    print("="*40)

if __name__ == "__main__":
    # Nhớ trỏ đúng vào file dữ liệu sạch của bạn
    evaluate_legal_ir(DATA_FILE, num_samples=100)