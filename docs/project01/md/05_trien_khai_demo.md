# CHƯƠNG 5. TRIỂN KHAI VÀ DEMO

## 5.1. Công nghệ và tổ chức mã nguồn

Hệ thống viết bằng Python 3.12 cho phía máy chủ và JavaScript thuần cho giao diện, chạy hoàn toàn trên máy cá nhân (CPU, không GPU). Bảng 5.1 tóm tắt tổ chức mã.

Bảng 5.1. Tổ chức mã nguồn của Project 01.

| Thư mục / tệp | Vai trò |
|---|---|
| `project01/train/` | Huấn luyện và đánh giá ngoại tuyến: `brfss.py` (ánh xạ BRFSS 2025), `train_dl.py` (MLP, PyTorch), `eval_trust.py` (độ tin cậy, công bằng), `train_rl.py` (Q-learning), `build_kg.py`, `build_pdf_corpus.py`, `eval_rag.py` |
| `project01/artifacts/` | Sản phẩm huấn luyện: `dl_model.npz`, `dl_metrics.json`, `trust_metrics.json`, `kg.json`, `rl_qtable.json`, đoạn PDF |
| `project01/mas/` | Các agent và dịch vụ: `orchestrator.py`, `dl_agent.py`, `kb.py`, `neo4j_kb.py`, `rules.py`, `critic.py`, `rl.py`, `report.py`, `ask.py`, `whatif.py`, `followup.py`, `pdf_report.py`, `tts.py`, `stt.py`, `trust.py` |
| `project01/server.py` | Máy chủ HTTP, bảng định tuyến `/api/...` |
| `project01/static/` | Giao diện: `index.html`, `app.js` (logic), `scene.js` (phòng khám 3D bằng Three.js), `ask.js`, `trust.js`, `queue.js`, `explain.js` |
| `project01/report/` | Đo đánh giá (`measure.py`), hình (`figures.py`), ảnh giao diện (`screenshots.py`), số liệu báo cáo (`values.py`), dựng Word (`build.py`), notebook |
| `neo4j_db/` | Dựng KG tiểu đường chung trên Neo4j (Docker) |
| `tests/test_project01*.py` | Kiểm thử tự động bằng pytest |

Thư viện chính: NumPy cho suy luận, PyTorch và scikit-learn khi huấn luyện [@paszke2019; @pedregosa2011], driver `neo4j` cho Cypher, sentence-transformers (MiniLM) và transformers (Qwen2.5) cho truy hồi vector và sinh câu trả lời, matplotlib cho hình, reportlab cho PDF, Three.js cho cảnh 3D. Giọng đọc và nhận dạng giọng nói (Azure Speech) là tùy chọn, chỉ bật khi có khóa dịch vụ.

## 5.2. Phát triển và triển khai ứng dụng dự đoán

Quy trình phát triển đi theo năm bước, mỗi bước có tệp kết quả kiểm tra được:

1. **Dữ liệu**: `data_sources/brfss.py` tải tệp gốc BRFSS của CDC, làm sạch thành CSV; `project01/train/brfss.py` ánh xạ sang 17 đặc trưng.
2. **Huấn luyện ngoại tuyến**: `train_dl.py` chia dữ liệu, huấn luyện MLP bằng PyTorch, chọn epoch và hệ số quyết định trên validation, đánh giá một lần trên tập kiểm tra, kiểm định trên BRFSS 2024.
3. **Đóng gói mô hình**: trọng số, μ, σ và hệ số quyết định ghi vào `dl_model.npz` (vài chục KB); số liệu vào `dl_metrics.json`. Mã kiểm tra bản suy luận NumPy khớp PyTorch.
4. **Dịch vụ dự đoán**: lớp `DLAgent` nạp `dl_model.npz` một lần, cung cấp `predict()`; bộ điều phối và các API khác gọi nó trong cùng tiến trình.
5. **Kiểm thử và đo**: pytest kiểm tra hợp đồng dữ liệu (độ dài vectơ, tổng xác suất bằng 1, hồ sơ nguy cơ cao có chỉ số lớn hơn hồ sơ khỏe), kịch bản hội chẩn và tranh luận; `project01/report/measure.py` đo chất lượng và độ trễ.

Khi chạy, bốn thành phần tương tác như sau. **Giao diện** (trình duyệt) hiển thị biểu mẫu sinh tự động từ `GET /api/meta` (danh sách trường, nhãn, giới hạn), gửi `POST /api/consult` với hồ sơ JSON. **Backend** (`server.py`, `ThreadingHTTPServer` của thư viện chuẩn, lắng nghe 127.0.0.1 và ::1, cổng mặc định 8200) tra bảng định tuyến, gọi `Clinic.consult()`, bắt lỗi dữ liệu vào trả mã 400. **Dịch vụ dự đoán** là `DLAgent.predict()` bên trong bộ điều phối; **mô hình đã huấn luyện** là tệp `dl_model.npz` nạp sẵn trong bộ nhớ. Kết quả trả về là một JSON gồm danh sách sự kiện, tóm tắt và báo cáo (trung bình {{v:p.e2e.kb}} KB, phần lớn là ba ảnh PNG), giao diện phát lại từng lượt nói của các agent trong phòng khám 3D, rồi hiện thẻ kết quả và nút tải PDF (`POST /api/report/pdf`).

Bảng 5.2. Thời gian phản hồi đo qua HTTP (máy chủ khởi động bằng `server.py` như khi demo, máy khách cùng máy).
{{t:p.e2e}}

Máy chủ khởi động trong khoảng {{v:p.e2e.startup}} giây (nạp mô hình, KG từ Neo4j, chỉ mục BM25 của {{v:p.corpus}} đoạn, bảng Q). Hệ thống hiện chạy cục bộ; đóng gói Docker và triển khai lên máy chủ có xác thực người dùng là hướng phát triển (Chương 7).

![Hình 5.1. Biểu mẫu hồ sơ trong chế độ Khám bệnh, chọn bệnh nhân mẫu "Cô Hoa"; chân trang ghi kiến trúc mô hình, số hồ sơ huấn luyện và độ chính xác.](../../../figures/project01/ui_01_form.png){w=16}

:::question 40
Explain how you developed and deployed your diabetes prediction application. Describe the interaction between the user interface, backend, trained model, and prediction service. (Giải thích quá trình phát triển và triển khai ứng dụng dự đoán tiểu đường; tương tác giữa giao diện, backend, mô hình đã huấn luyện và dịch vụ dự đoán.)
:::

:::answer
**Trả lời ngắn.** Mô hình được huấn luyện ngoại tuyến bằng PyTorch, đóng gói thành tệp trọng số `dl_model.npz`, nạp một lần vào agent `DLAgent` trong máy chủ Python `server.py`; giao diện web gọi API JSON, máy chủ chạy bộ điều phối đa agent và trả kết quả để giao diện phát lại.

**Phát triển.** (1) Tải và làm sạch BRFSS 2025 (`data_sources/brfss.py`), ánh xạ 17 đặc trưng (`train/brfss.py`). (2) `train_dl.py`: chia 80/20 phân tầng, chuẩn hóa theo tập huấn luyện, huấn luyện MLP, chọn epoch và hệ số quyết định trên validation, đánh giá trên tập kiểm tra và BRFSS 2024. (3) Xuất trọng số, μ, σ, hệ số sang `dl_model.npz`, kiểm tra suy luận NumPy khớp PyTorch. (4) Viết `DLAgent`, tích hợp vào bộ điều phối. (5) Kiểm thử pytest, đo bằng `measure.py`.

**Tương tác khi chạy** (Hình 3.1):
- *Giao diện* (`static/`, Three.js): lấy cấu hình biểu mẫu từ `GET /api/meta`, gửi `POST /api/consult {profile}`.
- *Backend* (`server.py`, máy chủ HTTP đa luồng của thư viện chuẩn, cổng 8200): định tuyến, kiểm tra lỗi (dữ liệu sai trả 400), gọi `Clinic.consult()`.
- *Dịch vụ dự đoán*: `DLAgent.predict()` chuẩn hóa hồ sơ, tính xác suất, chỉ số nguy cơ, yếu tố tác động; kết quả đi tiếp sang luật, phản biện, tri thức, huấn luyện viên.
- *Mô hình đã huấn luyện*: `dl_model.npz` nằm sẵn trong bộ nhớ, không nạp lại mỗi yêu cầu, không cần PyTorch lúc chạy.
- Backend trả JSON (sự kiện, tóm tắt, báo cáo); giao diện phát lại cuộc hội chẩn, hiện thẻ kết quả, cho tải PDF.

**Số đo.** Qua HTTP: hội chẩn đầy đủ trung vị {{v:p.e2e.consult50}} ms (p95 {{v:p.e2e.consult95}} ms), hỏi đáp {{v:p.e2e.ask50}} ms; riêng bước dự đoán {{v:p.lat.predictor.p50}} ms. Hiện ứng dụng triển khai cục bộ trên máy cá nhân; chưa đóng gói lên máy chủ công khai.
:::

## 5.3. Demo một kịch bản người dùng

Kịch bản được chọn là hồ sơ mẫu **Cô Hoa, 41 tuổi**: cân nặng bình thường, lối sống lành mạnh, nhưng xét nghiệm gần đây cho đường huyết lúc đói 190 mg/dL. Đây là tình huống thực tế khó: mọi câu hỏi khảo sát đều "đẹp", chỉ có số đo trực tiếp báo động. Toàn bộ kịch bản được chạy lại bằng `project01/report/measure.py` (bước `scenario`) và ảnh chụp bằng `project01/report/screenshots.py` trên ứng dụng đang chạy.

**Bước 1 – Nhập hồ sơ** (Hình 5.1). Người dùng chọn bệnh nhân mẫu, bấm "Bắt đầu khám".

**Bước 2 – Hội chẩn.** Bảng 5.3 là toàn bộ {{v:p.sc.events}} lượt trao đổi giữa các agent. Bác sĩ dữ liệu ước lượng không tiểu đường {{v:p.sc.none}}, tiền tiểu đường {{v:p.sc.pre}}, tiểu đường {{v:p.sc.dia}} (chỉ số nguy cơ {{v:p.sc.index}}, mức *{{v:p.sc.mlp_level}}*). Thủ thư tri thức đối chiếu {{v:p.sc.kg_nodes}} khái niệm KG và trích đoạn NIDDK về chẩn đoán. Hộ lý an toàn kích hoạt {{v:p.sc.flags}}; luật nâng mức cơ sở lên *{{v:p.sc.base_level}}*. Bác sĩ phản biện phát hiện mâu thuẫn giữa mô hình và số đo, mở {{v:p.sc.rounds}} vòng tranh luận (Hình 5.2): Bác sĩ dữ liệu thừa nhận nó không có đường huyết trong đầu vào, Hộ lý dẫn luật R3, Thủ thư trích đoạn định nghĩa xét nghiệm đường huyết lúc đói, phản biện kết luận ưu tiên số đo và nâng mức lên **{{v:p.sc.level}}**.

Bảng 5.3. Diễn biến hội chẩn của kịch bản Cô Hoa (sinh bởi hệ thống, rút gọn nội dung).
{{t:p.scenario}}

![Hình 5.2. Vòng tranh luận trong phòng khám 3D: Bác sĩ phản biện nêu mâu thuẫn giữa đường huyết đo được và nguy cơ thấp của mô hình; khung bên phải là diễn biến hội chẩn.](../../../figures/project01/ui_02_debate.png){w=16}

**Bước 3 – Kết quả** (Hình 5.3). Thẻ kết quả hiện mức *{{v:p.sc.level}}*, ba xác suất, thẻ phản biện giải thích vì sao mức được nâng, lời khuyên đầu tiên: "{{v:p.sc.advice1}}", trích dẫn có liên kết tới trang nguồn ({{v:p.sc.cite1}}), kế hoạch một ngày của huấn luyện viên và báo cáo hình, bảng tải được dưới dạng PDF. Toàn bộ xử lý phía máy chủ mất {{v:p.sc.total_ms}} ms.

![Hình 5.3. Thẻ kết quả hội chẩn: đồng hồ mức nguy cơ, xác suất ba lớp và thẻ phản biện cho biết mức được nâng vì đường huyết 190 mg/dL vượt ngưỡng ADA.](../../../figures/project01/ui_03_result.png){w=16}

**Bước 4 – Hỏi tiếp.** Ở tab Hỏi bác sĩ, người dùng hỏi "{{v:p.sc.q}}". Hệ thống khớp các nút KG ({{v:p.sc.ask_nodes}}), truy hồi lai và trả lời bằng trích nguyên văn có số trích dẫn, kèm câu mở đầu nhắc hồ sơ của người dùng và lời nhắc không thay thế bác sĩ, trong {{v:p.sc.ask_s}} giây; nguồn: {{v:p.sc.ask_cites}}. Hình 5.4 là giao diện tab này với một câu hỏi về xét nghiệm A1C.

![Hình 5.4. Tab Hỏi bác sĩ: câu trả lời trích nguyên văn có số trích dẫn, danh sách nguồn NIDDK có liên kết, ghi chú cách xử lý; Thủ thư tri thức trong phòng khám 3D thông báo kết quả.](../../../figures/project01/ui_04_ask.png){w=16}

Hai chế độ khác của demo minh họa các agent còn lại: **Bản đồ tri thức** (Hình 5.5) vẽ KG dạng 3D và làm sáng các nút khớp câu hỏi; **Độ tin cậy** (Hình 6.1) trình bày số liệu kiểm định mô hình cho người dùng phổ thông.

![Hình 5.5. Tab Bản đồ tri thức: đồ thị khái niệm 3D, các nút liên quan câu hỏi "Which test diagnoses prediabetes?" được làm sáng, khung phải là đoạn trích và các khái niệm khớp.](../../../figures/project01/ui_06_kg.png){w=16}

:::question 49
Demonstrate your completed Multi-Agent System on your laptop. Choose one realistic user scenario and explain the processing steps, agent interactions, retrieved knowledge, and final response. (Demo hệ đa agent trên máy tính: chọn một kịch bản thực tế, giải thích các bước xử lý, tương tác agent, tri thức truy hồi và câu trả lời cuối.)
:::

:::answer
**Kịch bản.** Cô Hoa, 41 tuổi, BMI bình thường, lối sống lành mạnh, nhưng đường huyết lúc đói đo được 190 mg/dL. Chạy `python project01/server.py --open`, chọn bệnh nhân mẫu "Cô Hoa", bấm khám (Hình 5.1).

**Các bước và tương tác** ({{v:p.sc.events}} sự kiện, Bảng 5.3):
1. Bác sĩ trưởng chào, giao việc cho Bác sĩ dữ liệu.
2. Bác sĩ dữ liệu (MLP): không tiểu đường {{v:p.sc.none}}, tiền {{v:p.sc.pre}}, tiểu đường {{v:p.sc.dia}}, chỉ số {{v:p.sc.index}} → mức *{{v:p.sc.mlp_level}}* (hồ sơ khảo sát "đẹp", mô hình không thấy đường huyết).
3. Thủ thư tri thức: chọn {{v:p.sc.kg_nodes}} khái niệm KG liên quan, trích đoạn NIDDK về chẩn đoán.
4. Hộ lý an toàn: luật R3 (đường huyết đói ≥ 126 mg/dL) → mức cơ sở *{{v:p.sc.base_level}}*.
5. Bác sĩ phản biện: phép thử C1 phát hiện mâu thuẫn, {{v:p.sc.rounds}} vòng tranh luận (Hình 5.2): Bác sĩ dữ liệu thừa nhận giới hạn, Hộ lý dẫn R3, Thủ thư trích định nghĩa xét nghiệm FPG (đoạn `tests-diagnosis:8`), phản biện kết luận ưu tiên số đo trực tiếp → nâng lên **{{v:p.sc.level}}**.
6. Huấn luyện viên RL gợi ý kế hoạch một ngày; Thư ký vẽ 3 hình, 7 bảng.
7. Bác sĩ trưởng kết luận.

**Tri thức truy hồi.** Đoạn NIDDK về chẩn đoán tiền tiểu đường và xét nghiệm đường huyết lúc đói, có URL (Hình 5.3); KG cung cấp quan hệ Tiểu đường `DIAGNOSED_BY` FPG (tiêu chuẩn FPG ≥ 126 mg/dL).

**Câu trả lời cuối.** "Nguy cơ cao: nên đi xét nghiệm xác nhận sớm", lời khuyên đầu tiên: lặp lại xét nghiệm đường huyết đói, A1C để xác nhận; kèm trích dẫn, kế hoạch sinh hoạt, PDF và lời nhắc chỉ để học tập, không thay bác sĩ. Thời gian xử lý {{v:p.sc.total_ms}} ms.

**Hỏi tiếp.** "{{v:p.sc.q}}" ở tab Hỏi bác sĩ → trả lời trích nguyên văn có [1]–[3] và URL NIDDK trong {{v:p.sc.ask_s}} giây (Hình 5.4).

**Ý nghĩa.** Kịch bản cho thấy giá trị của kiến trúc đa agent: một mô hình đơn lẻ sẽ báo "nguy cơ thấp" và bỏ sót; luật an toàn và agent phản biện bắt được mâu thuẫn và nâng mức, trong khi vẫn giải thích minh bạch vì sao.
:::
