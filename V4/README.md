# Paper4 V4: hierarchical Transformer vs RFM/BG-NBD, audited under temporal evaluation

Bản thảo JADS: `paper.docx` và `paper.pdf`. Chưa nộp.

## Thứ tự chạy (Git Bash, Python 3.11, thư viện trong `../.deps`, GPU nếu có)

```
mkdir -p logs
py -3.11 data.py            # cohorts/UK.*, cohorts/CJ.*  (14.703 và 11.567 dự báo kiểm tra)
py -3.11 audit.py           # results/audit.csv: tái hiện pipeline gốc và gỡ từng lỗi
./retry.sh logs/audit_rank.log py -3.11 -W ignore audit_rank.py
./retry.sh logs/run_UK2.log py -3.11 -W ignore run.py UK
./retry.sh logs/run_CJ.log py -3.11 -W ignore run.py CJ
py -3.11 -W ignore evaluate.py UK CJ        # results/metrics.csv, seeds.csv, tests.csv, groups.csv
py -3.11 paper.py           # paper.docx từ official.docx + text/*.txt + tables.py
py -3.11 export_pdf.py      # paper.pdf (cần Microsoft Word trên Windows)
```

- Dữ liệu: `../Customer_Lifetime_Value_Prediction/data/raw/online_retail_II.csv` (SHA-256 32569A66…D3A9) và `../V2/transactions.rds` (Complete Journey, CC0).
- Mọi dự báo lưu kèm `id` và `date`; `evaluate.py` kiểm tra khóa trước khi chấm điểm.
- Chỉ chạy `run.py` qua `retry.sh`. Giữ nguyên checkpoint trong `_parts/` và `optuna.db` để tiếp tục khi gặp lỗi. Chấm cả UK và CJ cùng lúc vì mỗi lần chấm sẽ ghi đè kết quả.
- Tinh chỉnh: Optuna TPE 20 lượt cho các mô hình cây và mạng nơ-ron trừ HT-orig (fit k<2, chấm k=2), sau đó fit lại trên k<3 với 5 seed.
- Văn bản: `text/paper_front.txt`, `text/paper_results.txt`, `text/paper_back.txt`; trích dẫn viết `[@key]` theo `text/refs.txt`, builder tự đánh số theo thứ tự xuất hiện.
