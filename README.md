# 3D Name Embedding Explorer (PCA & t-SNE)

Ứng dụng web **Streamlit** trực quan hóa vector embedding của tên người trong không gian 2D và 3D, hỗ trợ tính toán **Cosine Similarity** và giảm chiều bằng **PCA** / **t-SNE**.

## Tính năng chính

- **Nhập dữ liệu linh hoạt**: Nhập danh sách tên thủ công (mỗi tên một dòng) hoặc tải lên file `.txt` (có sẵn file mẫu `Input.txt`).
- **Hai mô hình Embedding (384 chiều, chuẩn hóa L2)**:
  - `sentence-transformers/all-MiniLM-L6-v2`
  - `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2`
- **Tính Cosine Similarity trên vector gốc 384 chiều**:
  - Xây dựng ma trận Cosine Similarity đầy đủ.
  - Xếp hạng độ tương đồng với tên gốc và xác định tên gần nhất.
- **Giảm chiều & Trực quan hóa tương tác (Plotly)**:
  - Hỗ trợ **PCA** (kèm tỷ lệ phương sai giải thích từng trục `PC1`, `PC2`, `PC3` và tổng phương sai bảo toàn).
  - Hỗ trợ **t-SNE** (tùy chỉnh `perplexity`, giữ `random_state=42` để tái lập kết quả).
  - Chọn hiển thị không gian **2D**, **3D**, hoặc **Cả 2D và 3D** song song.
- **Tokenization minh họa**: Hiển thị cách tách token bằng `tiktoken` (`gpt-4o` / `o200k_base`) để minh họa.

---

## Yêu cầu hệ thống

- Python 3.10 trở lên
- Kết nối Internet ở lần chạy đầu tiên để tải mô hình từ Hugging Face và tokenizer `tiktoken`

---

## Hướng dẫn cài đặt và chạy dự án

### 1. Clone repository

```bash
git clone https://github.com/KhanhAnnnn/Vecto-Embedding-.git
cd Vecto-Embedding-
```

### 2. Tạo môi trường ảo và cài đặt thư viện

**Trên Windows (PowerShell):**

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

> Nếu PowerShell báo lỗi chặn chạy script `Activate.ps1`, bạn có thể chạy:
> `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` rồi thử lại, hoặc chạy trực tiếp bằng `.\.venv\Scripts\python.exe`.

**Trên macOS / Linux:**

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 3. Chạy ứng dụng

```bash
streamlit run 2models.py
```

Hoặc trên Windows nếu không kích hoạt `.venv`:

```powershell
.\.venv\Scripts\streamlit.exe run 2models.py
```

Sau khi chạy, mở trình duyệt tại địa chỉ được hiển thị (mặc định là `http://localhost:8501`).

---

## Cấu trúc thư mục

```text
.
├── 2models.py          # Mã nguồn chính của ứng dụng Streamlit
├── requirements.txt    # Danh sách các thư viện Python cần thiết
├── Input.txt           # File dữ liệu tên mẫu có thể tải lên trong giao diện
├── screenshots/        # Ảnh chụp kết quả trực quan hóa 8 cấu hình thực nghiệm
└── README.md           # Tài liệu hướng dẫn sử dụng
```
