import json
import re
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent
DATA_DIR = BASE_DIR / "data"
# Tạo thư mục data nếu chưa có
DATA_DIR.mkdir(parents=True, exist_ok=True)

OUTPUT_FILE = DATA_DIR / "legal_data_final_step2.jsonl"

# ===== 1. CẤU HÌNH THÔNG SỐ =====
CHUNK_SIZE = 400
CHUNK_OVERLAP = 80
MIN_WORDS = 20

# ===== 2. CÁC HÀM TIỆN ÍCH TỐI ƯU =====

def clean_text(text):
    if not text: return ""
    text = text.lower()
    text = re.sub(r"[^\w\s\d,._-]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text

def get_law_name_from_doc(doc_name):
    """
    Trích xuất tên luật chuẩn từ doc_name.
    Ví dụ: 'Luật Địa chất và Khoáng sản của Quốc hội...' -> 'Địa chất và Khoáng sản'
    """
    # Lấy phần văn bản trước chữ "của" hoặc dấu phẩy đầu tiên
    match = re.search(r"Luật\s+([^,]+)(?:\s+của|\s+số)", doc_name)
    if match:
        return match.group(1).strip()
    return doc_name.replace("Luật", "").strip()

def extract_metadata_v2(text, law_name_default=None):
    """
    Trích xuất Điều/Khoản thông minh hơn dựa trên cấu trúc văn bản pháp luật.
    """
    meta = {"dieu": None, "khoan": None, "luat": law_name_default}
    text_lower = text.lower()
    
    # 1. Tìm Điều (Thường đứng đầu context: 'điều 2. giải thích...')
    d_match = re.search(r"điều\s+(\d+)", text_lower)
    if d_match:
        meta["dieu"] = d_match.group(1)
        
    # 2. Tìm Khoản (Tìm cả trong câu hỏi và câu trả lời/context)
    k_match = re.search(r"khoản\s+(\d+)", text_lower)
    if k_match:
        meta["khoan"] = k_match.group(1)
            
    return meta

def get_sliding_window_chunks(text, size=CHUNK_SIZE, overlap=CHUNK_OVERLAP):
    words = text.split()
    if len(words) <= size:
        return [text]
    chunks = []
    for i in range(0, len(words), size - overlap):
        chunk = " ".join(words[i : i + size])
        chunks.append(chunk)
        if i + size >= len(words): break
    return chunks

# ===== 3. PIPELINE CHÍNH =====

def main():
    print("Đang tải Dataset...")
    ds = load_dataset("thangvip/vietnamese-legal-qa", split="train")
    df = pd.DataFrame(ds)

    df = df.drop_duplicates(subset=['article_content'])
    df['word_count'] = df['article_content'].apply(lambda x: len(str(x).split()))
    df = df[df['word_count'] >= MIN_WORDS]
    
    processed_data = []
    idx_counter = 0

    print("🛠️ Đang xử lý Metadata & Chunking...")
    for _, row in tqdm(df.iterrows(), total=len(df)):
        article_raw = row['article_content']
        qa_pairs = row['generated_qa_pairs']
        
        # Lấy tên luật chuẩn từ tiêu đề cột doc_name
        law_name = get_law_name_from_doc(row['doc_name'])
        
        # Trích xuất metadata gốc từ bài viết (Article)
        base_meta = extract_metadata_v2(article_raw, law_name_default=law_name)
        
        chunks = get_sliding_window_chunks(article_raw)
        
        for chunk_idx, chunk_text in enumerate(chunks):
            clean_chunk = clean_text(chunk_text)
            
            for qa in qa_pairs:
                question = qa.get("question", "")
                answer = qa.get("answer", "")
                if not question: continue

                # Tìm Khoản/Điều cụ thể trong câu hỏi hoặc câu trả lời nếu có
                # Vì câu trả lời (answer) thường ghi rõ "Khoản 1 Điều 5"
                qa_text_combined = f"{question} {answer}"
                qa_meta = extract_metadata_v2(qa_text_combined)
                
                final_meta = {
                    "dieu": base_meta["dieu"] or qa_meta["dieu"],
                    "khoan": qa_meta["khoan"] or base_meta["khoan"],
                    "luat": law_name
                }
                
                processed_data.append({
                    "id": idx_counter,
                    "chunk_id": chunk_idx,
                    "raw_question": question,
                    "clean_question": clean_text(question),
                    "answer": answer,
                    "context": clean_chunk,
                    "metadata": {
                        "doc_name": row['doc_name'],
                        "doc_type": row['doc_type_name'],
                        "legal_entities": final_meta
                    }
                })
                idx_counter += 1

    print(f"Đang lưu dữ liệu vào: {OUTPUT_FILE}")
    with open(OUTPUT_FILE, "w", encoding="utf-8") as f:
        for item in processed_data:
            f.write(json.dumps(item, ensure_ascii=False) + "\n")

    print(f"HOÀN THÀNH! Tổng cộng {idx_counter} bản ghi đã được xử lý.")

if __name__ == "__main__":
    main()