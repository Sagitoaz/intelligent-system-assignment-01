# Dữ liệu đã làm sạch (data/processed)

Mọi file ở đây là CSV, dùng chung cho các chương tiểu luận và Project 01. Dữ liệu gốc (định dạng XPT của CDC,
XML của MedQuAD, TSV của PrimeKG) chỉ là bộ đệm tạm trong `data/raw/`: các script tự tải lại khi cần nên có thể xóa.

| File | Nội dung | Nguồn, năm | Giấy phép | Số dòng | Số cột | Tạo bởi |
|---|---|---|---|---|---|---|
| `brfss2025.csv` | Khảo sát sức khỏe qua điện thoại, mỗi dòng một người trả lời hợp lệ | CDC BRFSS 2025 (bản mới nhất) | Công khai (chính phủ Hoa Kỳ) | 319.444 | 23 | `data_sources/brfss.py` |
| `brfss2024.csv` | Như trên, năm 2024 (thiếu câu hỏi huyết áp cao, cholesterol cao); dùng kiểm định theo thời gian | CDC BRFSS 2024 | Công khai (chính phủ Hoa Kỳ) | 409.462 | 23 | `data_sources/brfss.py` |
| `nhanes_2021_2023.csv` | Người lớn được khám và xét nghiệm máu: HbA1c, đường huyết đói, insulin, huyết áp, mỡ máu | CDC NHANES 08/2021–08/2023 (chu kỳ mới nhất) | Công khai (chính phủ Hoa Kỳ) | 6.002 | 32 | `data_sources/nhanes.py` |
| `pubmed_diabetes_2024_2026.csv` | Bài báo khoa học về tiểu đường (tiêu đề, tóm tắt, chủ đề, MeSH) | PubMed (NLM), xuất bản 2024–2026 | Siêu dữ liệu công khai của NLM | 19.492 | 7 | `neo4j_db/sources/pubmed.py` |
| `pubmed_citations_2024_2026.csv` | Cặp trích dẫn giữa các bài báo trong tập trên | NIH iCite (2026) | Công khai (CC0) | 24.420 | 2 | `neo4j_db/sources/pubmed.py` |
| `medquad_diabetes_qa.csv` | Cặp hỏi–đáp về tiểu đường từ các trang NIH (dùng đánh giá RAG) | MedQuAD (2019) | CC BY 4.0 | 345 | 7 | `neo4j_db/sources/medquad.py` |
| `primekg_diabetes_subgraph.csv` | Đồ thị con quanh 4 bệnh tiểu đường: thuốc, gen, chống chỉ định, pathway... | PrimeKG, Harvard (2023) | CC BY 4.0 | 5.820 | 7 | `neo4j_db/sources/primekg.py` |
| `stocks_daily_2015_2026.csv` | Giá ngày (mở, cao, thấp, đóng, đóng điều chỉnh, khối lượng) và lợi suất log của 14 cổ phiếu lớn Mỹ, chỉ số S&P 500 và 4 cổ phiếu HOSE; cờ bước nhảy vượt biên độ ±7% | Yahoo Finance qua yfinance, 01/2015 – 12/2026 | Dữ liệu công khai, chỉ dùng cho học tập | 56.588 | 11 | `tieuluan/ch4_rnn/data.py` |
| `cgmacros_glucose_15min.csv` | Đường huyết liên tục (cảm biến Libre, mỗi 15 phút) của 45 người: khỏe mạnh, tiền tiểu đường, tiểu đường | CGMacros, PhysioNet (2025) | CC BY-NC-SA 4.0 (không đưa lên git, script tự tải) | 47.131 | 4 | `tieuluan/ch4_rnn/data_series.py` |
| `pm25_hanoi_hourly_2022_2026.csv` | Nồng độ PM2.5 theo giờ ở Hà Nội (mô hình CAMS) | Open-Meteo, 08/2022 – 12/2026 | CC BY 4.0 | 38.393 | 2 | `tieuluan/ch4_rnn/data_series.py` |

## Các cột

- **brfss2025.csv**: `year`, `diabetes_status`, `diabetes_type`, `age_group`, `age_code`, `sex`, `bmi`, `physical_activity`, `high_blood_pressure`, `high_cholesterol`, `smoker_status`, `heavy_alcohol`, `general_health`, `mental_health_days`, `physical_health_days`, `heart_disease`, `stroke`, `kidney_disease`, `difficulty_walking`, `income_group`, `education`, `state`, `survey_weight`
- **brfss2024.csv**: `year`, `diabetes_status`, `diabetes_type`, `age_group`, `age_code`, `sex`, `bmi`, `physical_activity`, `high_blood_pressure`, `high_cholesterol`, `smoker_status`, `heavy_alcohol`, `general_health`, `mental_health_days`, `physical_health_days`, `heart_disease`, `stroke`, `kidney_disease`, `difficulty_walking`, `income_group`, `education`, `state`, `survey_weight`
- **nhanes_2021_2023.csv**: `seqn`, `sex`, `age`, `race`, `income_poverty_ratio`, `hba1c`, `fasting_glucose`, `insulin`, `bmi`, `waist_cm`, `sbp`, `dbp`, `total_cholesterol`, `hdl`, `ldl`, `triglycerides`, `diabetes_status`, `diagnosed_diabetes`, `undiagnosed_diabetes`, `told_prediabetes`, `takes_insulin`, `takes_diabetes_pills`, `told_high_bp`, `told_high_cholesterol`, `ever_smoked`, `current_smoker`, `physically_active`, `heart_failure`, `coronary_disease`, `heart_attack`, `stroke`, `exam_weight`
- **pubmed_diabetes_2024_2026.csv**: `pmid`, `topic`, `year`, `journal`, `title`, `abstract`, `mesh`
- **pubmed_citations_2024_2026.csv**: `citing_pmid`, `cited_pmid`
- **medquad_diabetes_qa.csv**: `qid`, `question`, `qtype`, `focus`, `answer`, `publisher`, `url`
- **primekg_diabetes_subgraph.csv**: `head_id`, `head_name`, `head_type`, `relation`, `tail_id`, `tail_name`, `tail_type`
- **stocks_daily_2015_2026.csv**: `date`, `ticker`, `market`, `open`, `high`, `low`, `close`, `adj_close`, `volume`, `log_return`, `suspect_jump`
- **cgmacros_glucose_15min.csv**: `subject`, `group`, `time`, `glucose` (mg/dL)
- **pm25_hanoi_hourly_2022_2026.csv**: `time`, `pm25` (µg/m³)
