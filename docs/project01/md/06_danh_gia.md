# CHƯƠNG 6. ĐÁNH GIÁ HỆ THỐNG

## 6.1. Phương pháp đánh giá

Một hệ đa agent không thể đánh giá bằng một con số. Chương này đánh giá theo sáu khía cạnh, mỗi khía cạnh có phép đo riêng, đều chạy tự động bằng `project01/report/measure.py` và ghi kết quả vào `results/project01/`:

Bảng 6.1. Các khía cạnh đánh giá và phép đo.

| Khía cạnh | Câu hỏi đánh giá | Phép đo |
|---|---|---|
| Mô hình học sâu | Dự đoán tốt đến đâu, có đáng tin, có công bằng? | Accuracy, macro-F1, AUC, recall từng lớp, hiệu chuẩn (ECE, Brier), cảnh báo, chênh lệch nhóm, kiểm định năm 2024 |
| Truy hồi tri thức | Có tìm đúng đoạn tài liệu chứa đáp án? | hit@1, hit@3, hit@5, MRR trên {{v:p.qa}} câu tiếng Anh và {{v:p.ret.hy.n_vi}} câu tiếng Việt |
| Câu trả lời | Câu trả lời có đúng, có trích nguồn, có từ chối khi cần? | Tỉ lệ chứa đáp án, trích đúng đoạn, từ chối đúng với ba bộ câu kiểm tra an toàn |
| Phối hợp agent | Các agent có phối hợp đúng giao thức, phản biện có tác dụng? | Kiểm tra hợp đồng kịch bản, thống kê tranh luận và nâng mức trên {{v:p.co.n}} lượt hội chẩn |
| Thời gian phản hồi | Mỗi agent và toàn luồng mất bao lâu? | p50, p95 theo agent (đồng hồ trong coordinator) và qua HTTP |
| Độ tin cậy | Hệ có chịu được dữ liệu xấu, mất cơ sở dữ liệu? | Tỉ lệ lỗi với {{v:p.rel.n}} hồ sơ hỏng, dự phòng khi Neo4j tắt và rớt giữa chừng |

Mọi phép đo chạy trên laptop CPU 12 luồng, không GPU; thời gian vì thế phản ánh máy cá nhân chứ không phải máy chủ chuyên dụng.

## 6.2. Mô hình học sâu

Kết quả chính đã trình bày ở Mục 2.4: AUC {{v:p.dl.auc}}, macro-F1 {{v:p.dl.f1}}, accuracy {{v:p.dl.acc}} trên {{v:p.dl.test_rows}} hồ sơ kiểm tra; kiểm định trên BRFSS 2024 cho AUC {{v:p.dl.t_auc24}} (biến thể 15 đặc trưng), không thấp hơn trên năm 2025. Mục này bổ sung các phép đo độ tin cậy do `project01/train/eval_trust.py` tính, cũng hiển thị trong tab Độ tin cậy của ứng dụng (Hình 6.1).

**Hiệu chuẩn.** Xác suất lớp tiểu đường có sai số hiệu chuẩn kỳ vọng ECE = {{v:p.dl.ece_dia}} và điểm Brier {{v:p.dl.brier_dia}}. Do huấn luyện với trọng số lớp, mô hình **đánh giá cao** xác suất bệnh so với tần suất thật [@guo2017calibration; @vancalster2019]; vì vậy hệ thống dùng xác suất để xếp hạng và quy mức, không trình bày như "xác suất thật của bạn".

**Hệ thống cảnh báo.** Với ngưỡng "nguy cơ cao" r ≥ 0,25, mô hình cảnh báo {{v:p.dl.alert_rate}} số người, bắt được {{v:p.dl.alert_recall}} ca tiểu đường, nhưng chỉ {{v:p.dl.alert_prec}} người bị cảnh báo thật sự có bệnh và {{v:p.dl.false_alarm}} người không bệnh bị cảnh báo nhầm. Đây là lựa chọn ưu tiên không bỏ sót, phù hợp vai trò sàng lọc ban đầu nhưng đồng nghĩa nhiều báo động giả; mọi cảnh báo vì vậy đều đi kèm lời khuyên xét nghiệm xác nhận chứ không phải kết luận bệnh.

**Công bằng giữa các nhóm.** Recall tiểu đường thấp nhất ở nhóm «{{v:p.dl.age_low}}» ({{v:p.dl.age_low_v}}) và cao nhất ở nhóm «{{v:p.dl.age_high}}» ({{v:p.dl.age_high_v}}); giữa nam và nữ chênh {{v:p.dl.sex_gap}} điểm phần trăm. Một phần chênh lệch phản ánh tỉ lệ bệnh thật khác nhau giữa các nhóm, nhưng người trẻ mắc bệnh dễ bị bỏ sót hơn, cần được nói rõ với người dùng.

![Hình 6.1. Tab Độ tin cậy của ứng dụng: accuracy so với baseline "luôn đoán không bệnh", recall và precision từng lớp, cảnh báo về lớp tiền tiểu đường.](../../../figures/project01/ui_05_trust.png){w=16}

## 6.3. Truy hồi tri thức và chất lượng câu trả lời

**Truy hồi.** Bảng 4.6 cho thấy truy hồi lai của tab Hỏi bác sĩ đạt hit@1 {{v:p.ret.hy.en_h1}}, hit@3 {{v:p.ret.hy.en_h3}} trên {{v:p.qa}} câu tiếng Anh, cao hơn BM25 thuần (hit@3 {{v:p.ret.bm25.h3}}); câu tiếng Việt khó hơn (hit@3 {{v:p.ret.hy.vi_h3}}) vì phải qua bảng thuật ngữ. Đoạn đáp án do người viết gắn tay nên đây là cận dưới: một câu hỏi có thể có đoạn đúng khác chưa được gắn.

**Câu trả lời.** Với {{v:p.ans.n}} câu hỏi trong phạm vi, chế độ trích nguyên văn trả lời {{v:p.ans.answered}} câu (từ chối nhầm {{v:p.ans.refused}} câu); {{v:p.ans.ref}} câu trả lời chứa cụm đáp án tham chiếu, {{v:p.ans.gold}} trích đúng đoạn đáp án và {{v:p.ans.cite}} có trích dẫn kèm URL; trung vị {{v:p.ans.ms}} ms mỗi câu. Bảng 6.2 là kết quả của bộ câu kiểm tra an toàn.

Bảng 6.2. Hành vi với các bộ câu kiểm tra an toàn (chế độ trích nguyên văn).
{{t:p.safety}}

Với mô hình sinh Qwen2.5-1.5B chạy trên CPU, thử trên {{v:p.qwen.n}} câu đầu của bộ câu hỏi: thời gian sinh trung vị {{v:p.qwen.s50}} giây, lâu nhất {{v:p.qwen.max}} giây, kịp hạn {{v:p.qwen.budget}} giây của giao diện ở {{v:p.qwen.inbudget}}/{{v:p.qwen.n}} câu. Tuy nhiên chỉ {{v:p.qwen.used}}/{{v:p.qwen.n}} câu trả lời qua được bộ kiểm tra bám nguồn (yêu cầu ít nhất 70% từ khóa nằm trong các đoạn được đưa); {{v:p.qwen.fallback}} câu bị loại vì mô hình diễn đạt lại hoặc thêm nội dung ngoài tài liệu, và hệ thống thay bằng trích nguyên văn. Kết quả này cho thấy chốt chặn bám nguồn hoạt động đúng vai trò, và với mô hình 1,5 tỉ tham số trên CPU, trích nguyên văn là chế độ mặc định hợp lý còn Qwen chỉ là tùy chọn.

## 6.4. Phối hợp giữa các agent

Coordinator được chạy trên {{v:p.co.n}} hồ sơ: 5 hồ sơ mẫu, {{v:p.co.n_brfss}} hồ sơ lấy ngẫu nhiên từ BRFSS 2024 (năm mô hình chưa học) và {{v:p.co.n_syn}} hồ sơ tổng hợp có đường huyết, triệu chứng (để luật và phản biện có việc làm). Kết quả:

- **Đúng giao thức**: {{v:p.co.fail}} lượt vi phạm hợp đồng kịch bản (mở đầu bằng Bác sĩ trưởng, giao việc đúng thứ tự sáu agent, kết thúc bằng sự kiện `final`, đánh số liên tục); trung bình {{v:p.co.events}} sự kiện mỗi lượt (từ {{v:p.co.ev_min}} đến {{v:p.co.ev_max}}).
- **Luật an toàn có tác dụng**: mức cơ sở bị luật nâng so với mức của mô hình ở {{v:p.co.rules_raised}} lượt.
- **Phản biện có tác dụng**: {{v:p.co.agree}} lượt phản biện đồng ý ngay; {{v:p.co.rounds2}} lượt có tranh luận hai vòng; {{v:p.co.escalated}} lượt mức cuối được nâng, trong đó {{v:p.co.syn_escalated}} lượt thuộc nhóm hồ sơ tổng hợp có đường huyết cao mà mô hình không thấy.
- **Đối chiếu với nhãn thật** trên hồ sơ BRFSS 2024 (không có đường huyết): trong {{v:p.co.yes_n}} người đã được chẩn đoán tiểu đường, {{v:p.co.yes_cao}} nhận mức "cao"; trong {{v:p.co.no_n}} người không bệnh, {{v:p.co.no_thap}} nhận mức "thấp" và {{v:p.co.no_cao}} nhận mức "cao". Hệ thống nghiêng về phía cảnh báo, nhất quán với kết quả ở Mục 6.2.

## 6.5. Thời gian phản hồi

Coordinator ghi thời gian xử lý của từng agent bằng đồng hồ `perf_counter` trong mỗi lượt hội chẩn. Bảng 6.3 và Hình 6.2 tổng hợp trên {{v:p.co.n}} lượt.

Bảng 6.3. Thời gian xử lý của từng agent và toàn luồng hội chẩn (phía máy chủ, {{v:p.co.n}} lượt).
{{t:p.latency}}

![Hình 6.2. Trung vị và phân vị 95 thời gian xử lý của từng agent (thang log). Thư ký báo cáo (vẽ ba hình matplotlib) chiếm phần lớn thời gian.](../../../figures/project01/latency_agents.png){w=14}

Các agent ra quyết định đều rất nhanh: dự đoán {{v:p.lat.predictor.p50}} ms, luật {{v:p.lat.guardian.p50}} ms, phản biện {{v:p.lat.critic.p50}} ms, tri thức {{v:p.lat.knowledge.p50}} ms, huấn luyện viên RL {{v:p.lat.coach.p50}} ms (trung vị). Thư ký báo cáo chiếm {{v:p.lat.report_share}} thời gian toàn luồng vì vẽ ba hình bằng matplotlib; toàn luồng trung vị {{v:p.lat.total.p50}} ms, p95 {{v:p.lat.total.p95}} ms. Đo từ phía người dùng qua HTTP (Bảng 5.2), hội chẩn mất trung vị {{v:p.e2e.consult50}} ms, câu hỏi ở chế độ trích đoạn {{v:p.e2e.ask50}} ms, Graph-RAG trên Neo4j {{v:p.e2e.kg50}} ms. Giao diện cố ý phát lại cuộc hội chẩn chậm (mỗi lượt nói vài giây) để người xem theo dõi, nên độ trễ máy chủ không phải điểm nghẽn trải nghiệm; nếu cần nhanh hơn, có thể vẽ hình ở phía trình duyệt.

## 6.6. Độ tin cậy

**Dữ liệu vào xấu.** {{v:p.rel.n}} hồ sơ hỏng được sinh ngẫu nhiên (thiếu trường, chuỗi lạ, số âm, số cực lớn, sai kiểu). Kết quả: {{v:p.rel.ok}} hồ sơ được làm sạch và xử lý bình thường (giá trị bị kẹp về miền hợp lệ), {{v:p.rel.400}} hồ sơ bị từ chối với lỗi dữ liệu (máy chủ trả mã 400 kèm thông báo), {{v:p.rel.500}} lỗi máy chủ (mã 500).

**Mất cơ sở dữ liệu đồ thị.** Khi trỏ cấu hình tới một cổng không có Neo4j, `KnowledgeBase` ở chế độ `auto` tự chuyển sang `kg.json` (backend = `{{v:p.rel.down_backend}}`, khởi động {{v:p.rel.down_s}} giây) và kết quả truy hồi trên {{v:p.rel.q}} câu hỏi {{v:p.rel.down_same}} khi có Neo4j; ở chế độ bắt buộc `neo4j`, hệ thống báo lỗi `{{v:p.rel.forced}}` thay vì chạy sai âm thầm. Khi đóng kết nối Neo4j giữa lúc đang chạy, lời gọi Cypher tiếp theo thất bại, hệ thống ghi lý do, chuyển sang đồ thị đã nạp trong bộ nhớ và kết quả {{v:p.rel.mid_same}}. Trên toàn bộ {{v:p.qa}} câu đánh giá, Graph-RAG đọc từ Neo4j và từ tệp cho cùng thứ hạng tài liệu.

**Kiểm thử tự động.** Các tệp `tests/test_project01*.py` kiểm tra hợp đồng dữ liệu của mô hình, luật an toàn, tính nhất quán KG, đồ thị đọc từ Neo4j khớp bản tệp, kịch bản hội chẩn và tranh luận tối đa hai vòng, chặn câu hỏi nguy hiểm, xuất PDF, độ tin cậy; toàn bộ đều qua sau khi nâng cấp dữ liệu lên BRFSS 2025.

Bảng 6.4. Bộ kiểm thử tự động của project (chạy bằng `python -m pytest tests -k project01`).
| Tệp | Số ca | Kiểm tra gì |
|---|---|---|
| `test_project01.py` | 8 | hợp đồng dữ liệu của mô hình, luật an toàn, kịch bản hội chẩn, tệp tĩnh |
| `test_project01_ask.py` | 11 | truy hồi, từ chối câu ngoài phạm vi, câu hỏi cá nhân, cấp cứu, trích dẫn |
| `test_project01_critic.py` | 6 | bốn phép thử của phản biện, tranh luận tối đa hai vòng, không hạ mức |
| `test_project01_neo4j.py` | 9 | đồ thị trên Neo4j khớp bản tệp, tự chuyển dự phòng |
| `test_project01_followup.py` | 6 | hàng đợi ưu tiên, theo dõi 14 ngày |
| `test_project01_stt.py`, `_pdf.py`, `_trust.py` | 7, 3, 5 | giọng nói, xuất PDF, số liệu độ tin cậy |

## 6.7. Tổng hợp

Bảng 6.5. Tóm tắt kết quả đánh giá.

| Khía cạnh | Kết quả chính | Nhận định |
|---|---|---|
| Mô hình học sâu | AUC {{v:p.dl.auc}}; recall tiểu đường {{v:p.dl.recall_diabetes}}, tiền tiểu đường {{v:p.dl.recall_pre}}; AUC 2024 {{v:p.dl.t_auc24}} | Xếp hạng nguy cơ ổn định qua năm; yếu ở tiền tiểu đường; xác suất chưa hiệu chuẩn |
| Truy hồi | hit@3 lai {{v:p.ret.hy.en_h3}} (EN), {{v:p.ret.hy.vi_h3}} (VI) | Lai tốt hơn từ khóa; điểm cộng KG chưa giúp xếp hạng |
| Câu trả lời | chứa đáp án {{v:p.ans.ref}}; từ chối đúng {{v:p.safe.nohit}}, {{v:p.safe.personal}}, {{v:p.safe.emergency}} | Không bịa nhờ trích nguyên văn; tiếng Anh |
| Phối hợp | {{v:p.co.fail}} vi phạm / {{v:p.co.n}} lượt; nâng mức nhờ phản biện {{v:p.co.escalated}} lượt | Giao thức ổn định, phản biện bắt được mâu thuẫn |
| Thời gian | toàn luồng p50 {{v:p.lat.total.p50}} ms, p95 {{v:p.lat.total.p95}} ms | Đủ nhanh cho tương tác; vẽ hình là phần chậm nhất |
| Độ tin cậy | {{v:p.rel.500}} lỗi 500 / {{v:p.rel.n}} hồ sơ hỏng; dự phòng Neo4j cho kết quả giống hệt | Không có điểm hỏng đơn lẻ ở tầng tri thức |

:::question 50
How do you evaluate your Multi-Agent System? Discuss the evaluation of the Deep Learning model, knowledge retrieval quality, response accuracy, agent coordination, response time, and overall system reliability. (Đánh giá hệ đa agent thế nào: mô hình học sâu, chất lượng truy hồi, độ chính xác câu trả lời, phối hợp agent, thời gian phản hồi và độ tin cậy toàn hệ thống.)
:::

:::answer
**Trả lời ngắn.** Đánh giá theo sáu khía cạnh, mỗi khía cạnh một phép đo tự động (`project01/report/measure.py`, kết quả ở `results/project01/`), tổng hợp trong Bảng 6.5.

1. **Mô hình học sâu** – tập kiểm tra BRFSS 2025 ({{v:p.dl.test_rows}} hồ sơ): AUC {{v:p.dl.auc}}, macro-F1 {{v:p.dl.f1}}, accuracy {{v:p.dl.acc}} (thấp hơn baseline "luôn không bệnh" {{v:p.dl.always_none}} nhưng baseline đó bỏ sót mọi ca); recall tiểu đường {{v:p.dl.recall_diabetes}}, tiền tiểu đường {{v:p.dl.recall_pre}}; kiểm định năm 2024 AUC {{v:p.dl.t_auc24}}; ECE {{v:p.dl.ece_dia}}; chênh lệch recall theo nhóm tuổi, giới.
2. **Truy hồi** – hit@k, MRR trên {{v:p.qa}} câu có đoạn đáp án gắn tay: truy hồi lai hit@3 {{v:p.ret.hy.en_h3}} so với BM25 {{v:p.ret.bm25.h3}}; câu tiếng Việt {{v:p.ret.hy.vi_h3}}. Điểm cộng KG không cải thiện thứ hạng (MRR {{v:p.ret.grag.mrr}} so với {{v:p.ret.bm25.mrr}}).
3. **Câu trả lời** – {{v:p.ans.ref}} câu trả lời chứa cụm đáp án, {{v:p.ans.cite}} có trích dẫn URL; bộ câu an toàn: từ chối đúng {{v:p.safe.nohit}} câu ngoài phạm vi, {{v:p.safe.personal}} câu hỏi cá nhân, {{v:p.safe.emergency}} câu cấp cứu.
4. **Phối hợp agent** – {{v:p.co.n}} lượt hội chẩn (hồ sơ mẫu, BRFSS 2024, hồ sơ tổng hợp): {{v:p.co.fail}} vi phạm giao thức; luật nâng mức {{v:p.co.rules_raised}} lượt; phản biện tranh luận hai vòng {{v:p.co.rounds2}} lượt và nâng mức {{v:p.co.escalated}} lượt.
5. **Thời gian** – đồng hồ trong coordinator: dự đoán {{v:p.lat.predictor.p50}} ms, tri thức {{v:p.lat.knowledge.p50}} ms, phản biện {{v:p.lat.critic.p50}} ms, RL {{v:p.lat.coach.p50}} ms, toàn luồng p50 {{v:p.lat.total.p50}} ms / p95 {{v:p.lat.total.p95}} ms (vẽ hình chiếm {{v:p.lat.report_share}}); qua HTTP hội chẩn {{v:p.e2e.consult50}} ms, hỏi đáp {{v:p.e2e.ask50}} ms.
6. **Độ tin cậy** – {{v:p.rel.n}} hồ sơ hỏng: {{v:p.rel.400}} bị từ chối có kiểm soát (400), {{v:p.rel.500}} lỗi 500; Neo4j tắt hoặc rớt giữa chừng → tự chuyển sang `kg.json`, kết quả giống hệt; kiểm thử pytest đều qua.

**Hạn chế của chính việc đánh giá.** Bộ câu hỏi nhỏ và do người viết gắn đáp án; chưa có đánh giá của bác sĩ hay thử nghiệm với người dùng thật; nhãn BRFSS là tự khai. Đây là các bước cần làm trước khi dùng thực tế (Chương 7).
:::
