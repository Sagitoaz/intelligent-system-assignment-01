# CHƯƠNG 3. KIẾN TRÚC HỆ ĐA AGENT

## 3.1. Agent và hệ đa agent trong bài toán tư vấn sức khỏe

Theo Wooldridge và Jennings, một **agent** là hệ thống tính toán đặt trong một môi trường, có khả năng hành động **tự chủ** để đạt mục tiêu, với bốn tính chất: tự chủ, phản ứng với môi trường, chủ động theo mục tiêu và có khả năng giao tiếp xã hội [@wooldridge1995agents]. Một **hệ đa agent** gồm nhiều agent như vậy cùng giải quyết một vấn đề mà từng agent riêng lẻ không làm trọn được; các agent trao đổi thông điệp và được tổ chức theo một cấu trúc vai trò nhất định [@wooldridge2009mas; @horling2004org].

Trong Phòng khám AI, mỗi agent bọc **một kỹ thuật AI** và **một trách nhiệm**: học sâu ước lượng nguy cơ, Knowledge Graph và RAG cung cấp bằng chứng, luật cố định canh giữ an toàn, học tăng cường gợi ý hành động, và một agent phản biện kiểm tra chéo. Tổ chức được chọn là **điều phối tập trung** (một agent điều phối – nhiều agent chuyên môn), tương ứng mô hình phân cấp trong khảo sát của Horling và Lesser [@horling2004org]. Lựa chọn này phù hợp vì lời tư vấn y tế cần **một điểm chịu trách nhiệm cuối cùng** áp được quy tắc ưu tiên an toàn, và vì thứ tự xử lý có phụ thuộc rõ ràng: phải có dự đoán thì mới phản biện được, phải có mức nguy cơ thì huấn luyện viên mới dựng được bệnh nhân ảo.

## 3.2. Kiến trúc tổng thể

Hình 3.1 trình bày bốn tầng của hệ thống.

![Hình 3.1. Kiến trúc tổng thể của Phòng khám AI: giao diện web, máy chủ HTTP, hai coordinator (hội chẩn và hỏi đáp), các agent chuyên môn và tầng dữ liệu, mô hình.](../../../figures/project01/architecture.png){w=16}

- **Tầng giao diện** (`project01/static/`, HTML + JavaScript + Three.js): sáu chế độ Khám bệnh (phòng khám 3D, các agent là nhân vật lần lượt phát biểu), Sống 24 giờ, Bản đồ tri thức, Hỏi bác sĩ, Độ tin cậy, Hàng đợi. Giao diện không chứa thuật toán AI; nó gửi JSON và phát lại kết quả.
- **Tầng máy chủ** (`project01/server.py`): máy chủ HTTP của thư viện chuẩn Python nhận JSON, gọi hàm trong `project01/mas/`, trả JSON hoặc PDF.
- **Tầng điều phối**: `Clinic.consult()` (coordinator hội chẩn, agent Bác sĩ trưởng) cho luồng có hồ sơ; `AskEngine.ask()` cho luồng câu hỏi tự do.
- **Tầng agent chuyên môn** (`project01/mas/*.py`) và **tầng dữ liệu**: mô hình MLP (`dl_model.npz`), KG tiểu đường trên Neo4j (dự phòng `kg.json`), kho {{v:p.corpus}} đoạn tài liệu, bảng Q, vector MiniLM, mô hình ngôn ngữ Qwen2.5-1.5B.

**Cơ chế giao tiếp.** Các agent chạy trong cùng một tiến trình; coordinator gọi từng agent bằng lời gọi hàm đồng bộ, truyền và nhận **từ điển dữ liệu có cấu trúc** (hồ sơ đã chuẩn hóa, kết quả dự đoán, danh sách luật đã kích hoạt...). Mỗi lượt trao đổi được ghi thành một **sự kiện** `{agent, type, text, payload, to, round}`, với loại sự kiện đóng vai trò như "hành vi giao tiếp" (performative) trong FIPA ACL [@fipa2002acl]: `handoff` (giao việc), `tool` (báo kết quả công cụ), `cite` (trích dẫn), `alert` (cảnh báo), `debate` và `verdict` (tranh luận, phán quyết), `final` (kết luận). Danh sách sự kiện vừa là nhật ký kiểm toán (ai nói gì, dựa vào đâu), vừa là kịch bản để giao diện phát lại.

**Vì sao không dùng một agent duy nhất?** Một agent "làm tất cả" (ví dụ một mô hình ngôn ngữ lớn nhận hồ sơ và trả lời) gộp dự đoán, tri thức và an toàn vào một hộp đen: không biết con số đến từ đâu, không kiểm thử riêng từng phần được, và không có cơ chế nào ngăn nó bỏ qua dấu hiệu nguy hiểm. Kiến trúc đa agent cho bốn lợi ích có thể kiểm chứng: (1) mỗi kỹ thuật được dùng đúng chỗ mạnh của nó; (2) luật an toàn và số đo trực tiếp có quyền **ghi đè** mô hình thống kê; (3) agent phản biện tạo ra kiểm tra chéo thật giữa các nguồn bằng chứng độc lập; (4) thay được từng thành phần mà không động tới phần khác, ví dụ Knowledge Graph tự chuyển từ Neo4j sang tệp khi cơ sở dữ liệu tắt (Mục 6.6). Chi phí điều phối là rất nhỏ: phần việc của Bác sĩ trưởng chỉ mất khoảng {{v:p.lat.doctor.p50}} ms mỗi lượt hội chẩn (Bảng 6.3).

:::question 43
Present the overall architecture of your Multi-Agent Development for Diabetes project. Explain the main components and their relationships. Why did you choose a Multi-Agent System instead of a single-agent architecture? (Trình bày kiến trúc tổng thể của project, các thành phần chính, quan hệ giữa chúng và lý do chọn hệ đa agent thay vì một agent.)
:::

:::answer
**Trả lời ngắn.** Phòng khám AI có bốn tầng (Hình 3.1): giao diện web 3D → máy chủ HTTP `server.py` → hai coordinator (`Clinic.consult` cho hội chẩn, `AskEngine.ask` cho hỏi đáp) → các agent chuyên môn và tầng dữ liệu (mô hình MLP, KG tiểu đường trên Neo4j, kho {{v:p.corpus}} đoạn tài liệu, bảng Q, Qwen2.5).

**Thành phần và quan hệ.** Bác sĩ trưởng (điều phối) lần lượt giao việc cho sáu agent: Bác sĩ dữ liệu (MLP dự đoán nguy cơ), Thủ thư tri thức (KG + Graph-RAG), Hộ lý an toàn (10 luật), Bác sĩ phản biện (kiểm tra chéo, tối đa 2 vòng), Huấn luyện viên (Q-learning), Thư ký báo cáo (hình, bảng). Agent trao đổi qua từ điển dữ liệu; mỗi lượt được ghi thành sự kiện có loại `handoff`, `tool`, `cite`, `alert`, `debate`, `verdict`, `final`, giao diện phát lại thành cuộc hội chẩn. Kết quả dự đoán là đầu vào của luật, phản biện, tri thức và huấn luyện viên (Hình 3.2).

**Vì sao chọn đa agent.**
1. Mỗi việc cần một kỹ thuật khác: học từ dữ liệu, tri thức có nguồn, luật cố định, ra quyết định tuần tự.
2. An toàn: luật và số đo đường huyết được quyền nâng mức nguy cơ, mô hình thống kê không được hạ; một agent đơn khó bảo đảm điều này.
3. Kiểm tra chéo: Bác sĩ phản biện đối chiếu MLP với luật, số đo và tài liệu; trong {{v:p.co.n}} lượt hội chẩn thử nghiệm có {{v:p.co.escalated}} lượt mức nguy cơ được nâng nhờ phản biện (Mục 6.4).
4. Minh bạch và dễ bảo trì: biết rõ con số nào đến từ agent nào, kiểm thử riêng từng agent, thay KG Neo4j bằng tệp khi cơ sở dữ liệu tắt mà kết quả không đổi.

**Giới hạn.** Đây là tổ chức tập trung trong một tiến trình, giao tiếp đồng bộ; chưa phải hệ phân tán với agent tự chủ chạy độc lập (hướng phát triển ở Chương 7).
:::

## 3.3. Các agent và vai trò

Bảng 3.1 mô tả từng agent theo bốn khía cạnh: trách nhiệm, đầu vào, đầu ra và tương tác.

Bảng 3.1. Các agent của hệ thống (luồng hội chẩn) và tệp cài đặt.

| Agent (tệp) | Trách nhiệm và kỹ thuật | Đầu vào | Đầu ra | Tương tác |
|---|---|---|---|---|
| Bác sĩ trưởng (`orchestrator.py`) | Điều phối; quyết định mức nguy cơ cuối cùng theo quy tắc ưu tiên an toàn | Hồ sơ từ giao diện | Danh sách sự kiện, tóm tắt (mức, lời khuyên, trích dẫn), báo cáo | Giao việc tuần tự cho sáu agent, gom kết quả |
| Bác sĩ dữ liệu (`dl_agent.py`) | Ước lượng nguy cơ bằng MLP; giải thích bằng thay thế từng đặc trưng; what-if | Vectơ 17 đặc trưng | 3 xác suất, nhãn, chỉ số nguy cơ r, yếu tố tác động, what-if | Cung cấp r cho luật, phản biện, tri thức, huấn luyện viên |
| Thủ thư tri thức (`kb.py`, `neo4j_kb.py`) | Tra KG tiểu đường, Graph-RAG trên kho {{v:p.corpus}} đoạn | Khái niệm liên quan hồ sơ hoặc câu hỏi | Tối đa 3 đoạn trích có URL, các "sự kiện" từ cạnh KG | Trả bằng chứng cho điều phối và cho phản biện |
| Hộ lý an toàn (`rules.py`) | 10 luật cố định R1–R10 theo ngưỡng ADA/NIDDK | Hồ sơ (đường huyết, triệu chứng, BMI, bệnh nền), r | Danh sách luật kích hoạt (info/warn/danger) | Cờ đỏ luôn ưu tiên; là một bên trong tranh luận |
| Bác sĩ phản biện (`critic.py`) | Bốn phép thử C1–C4, tranh luận tối đa 2 vòng | Kết quả MLP, luật, hồ sơ, tài liệu | Mức cuối (có thể nâng), kết luận đồng ý/nâng mức, lượt tranh luận | Đối thoại với Bác sĩ dữ liệu, Hộ lý, Thủ thư |
| Huấn luyện viên (`rl.py`) | Q-learning dạng bảng trên mô phỏng đường huyết 24 giờ | Bệnh nhân ảo suy từ r, BMI, đường huyết | Kế hoạch 24 giờ, so sánh với luật và không can thiệp | Nhận r từ Bác sĩ dữ liệu qua điều phối |
| Thư ký báo cáo (`report.py`) | Vẽ 3 hình, lập 7 bảng tóm tắt | Mọi kết quả trên | Ảnh PNG (base64) và bảng | Dùng lại cho giao diện và xuất PDF |

**Hộ lý an toàn** áp các ngưỡng của ADA [@ada2025standards]: R1 đường huyết từ 250 mg/dL (nguy hiểm, đi khám trong ngày), R2 từ 200 kèm triệu chứng điển hình, R3 đường huyết đói từ 126 (ngưỡng tiểu đường, cần xét nghiệm lặp lại), R4 từ 100 đến 125 (vùng tiền tiểu đường), R5 dưới 70 (hạ đường huyết), R6 từ ba triệu chứng điển hình, R7 BMI từ 30, R8 huyết áp cao kèm mỡ máu cao và bệnh tim hoặc đột quỵ, R9 từ 45 tuổi chưa đo mỡ máu, R10 xác suất tiểu đường của mô hình từ 50%.

**Bác sĩ phản biện** chạy bốn phép thử: C1 đường huyết đo trực tiếp so với mức của MLP (mâu thuẫn nếu đường huyết đói từ 126 mà MLP không báo "cao"); C2 từ hai triệu chứng điển hình mà MLP báo "thấp"; C3 độ chắc chắn (hai lớp đầu cách nhau dưới 10 điểm phần trăm); C4 độ nhạy (đổi cân nặng ±5 kg làm mức đổi). Mâu thuẫn thật (C1, C2) mở tranh luận: vòng 1 phản biện nêu mâu thuẫn và Bác sĩ dữ liệu giải thích giới hạn của mình (không thấy đường huyết); vòng 2 Hộ lý dẫn luật, Thủ thư trích tài liệu, phản biện ra phán quyết. Mức cuối là mức cao nhất giữa mức cơ sở và "sàn" của các mâu thuẫn, nên chỉ có thể **giữ hoặc nâng**, không bao giờ hạ.

Ngoài luồng hội chẩn còn hai agent phục vụ chức năng mở rộng: **agent phân loại** (`followup.py`) xếp thứ tự khám cho tối đa 12 hồ sơ theo cờ đỏ và nguy cơ, và luồng **hỏi đáp** gồm bộ truy hồi và bộ sinh câu trả lời (Mục 3.5, Chương 4).

:::question 44
Identify the agents in your diabetes Multi-Agent System. For each agent, explain its responsibility, input, output, and interaction with other agents. (Liệt kê các agent; với mỗi agent nêu trách nhiệm, đầu vào, đầu ra và tương tác với agent khác.)
:::

:::answer
**Trả lời ngắn.** Luồng hội chẩn có bảy agent (Bảng 3.1), mỗi agent một tệp trong `project01/mas/`:

1. **Bác sĩ trưởng** (`orchestrator.py`, điều phối). Vào: hồ sơ. Ra: kịch bản sự kiện, mức nguy cơ cuối, lời khuyên, trích dẫn. Giao việc tuần tự cho sáu agent và áp quy tắc ưu tiên an toàn.
2. **Bác sĩ dữ liệu** (`dl_agent.py`, MLP). Vào: vectơ {{v:p.dl.n_features}} đặc trưng. Ra: ba xác suất, nhãn, chỉ số nguy cơ r, yếu tố tác động, what-if. Cung cấp r cho luật, phản biện, tri thức và huấn luyện viên.
3. **Thủ thư tri thức** (`kb.py`, `neo4j_kb.py`, KG + Graph-RAG). Vào: các khái niệm liên quan hồ sơ. Ra: tối đa 3 đoạn trích NIDDK/CDC có URL và các cạnh KG làm "sự kiện". Trả bằng chứng cho điều phối và cho phản biện.
4. **Hộ lý an toàn** (`rules.py`, 10 luật). Vào: đường huyết, triệu chứng, BMI, bệnh nền, r. Ra: luật kích hoạt mức info/warn/danger. Cờ "danger" buộc mức cuối là "cao".
5. **Bác sĩ phản biện** (`critic.py`). Vào: kết quả MLP, luật, hồ sơ, tài liệu. Ra: mức cuối và kết luận (đồng ý / nâng mức) sau tối đa 2 vòng tranh luận với Bác sĩ dữ liệu, Hộ lý và Thủ thư.
6. **Huấn luyện viên** (`rl.py`, Q-learning). Vào: bệnh nhân ảo suy từ r, BMI, đường huyết. Ra: kế hoạch 24 giờ và so sánh với huấn luyện viên theo luật, không huấn luyện viên.
7. **Thư ký báo cáo** (`report.py`). Vào: mọi kết quả trên. Ra: 3 hình, 7 bảng cho giao diện và PDF.

**Tương tác.** Không agent chuyên môn nào gọi trực tiếp agent khác (phản biện tự tra kho tài liệu bằng cùng bộ BM25 của Thủ thư và gọi lại mô hình để thử độ nhạy); mọi trao đổi đi qua Bác sĩ trưởng dưới dạng từ điển dữ liệu và được ghi thành sự kiện `handoff → tool/cite/alert → debate/verdict → final`. Mỗi lượt hội chẩn sinh trung bình {{v:p.co.events}} sự kiện; kiểm tra trên {{v:p.co.n}} lượt cho thấy thứ tự giao việc đúng ở mọi lượt ({{v:p.co.fail}} vi phạm).

Luồng hỏi đáp có thêm bộ chặn an toàn, bộ truy hồi lai và bộ sinh câu trả lời có kiểm tra bám nguồn (Mục 3.5).
:::

## 3.4. Tích hợp mô hình học sâu vào hệ đa agent

Mô hình MLP không đứng riêng mà được **bọc thành agent**: lớp `DLAgent` nạp trọng số một lần khi máy chủ khởi động, rồi phục vụ mọi yêu cầu bằng phép nhân ma trận NumPy. Agent điều phối gọi nó ở bước đầu tiên của hội chẩn, trong hàm `Clinic.patient()`:

```
prof = normalize(profile)              # làm sạch hồ sơ
dl   = self.dl.predict(prof)           # Bác sĩ dữ liệu: risk, label, risk_index, drivers, what_if
pat  = rl.patient_from_risk(dl["risk_index"], dl["bmi"], prof["fasting_glucose"])
```

Kết quả `dl` là một từ điển được chuyển tiếp cho các agent sau (Hình 3.2):

- **Hộ lý an toàn** nhận r và xác suất tiểu đường cho luật R10;
- **Bác sĩ trưởng** quy r thành mức cơ sở (thấp/trung bình/cao), sau đó luật có thể nâng mức;
- **Bác sĩ phản biện** so mức của MLP với đường huyết, triệu chứng (C1, C2), đọc độ chắc chắn (C3) và **gọi lại chính mô hình** với cân nặng ±5 kg để thử độ nhạy (C4);
- **Thủ thư tri thức** chọn thêm nút "Tiền tiểu đường", "Tiểu đường típ 2" khi xác suất tương ứng đủ lớn;
- **Huấn luyện viên** dùng r và BMI để đặt độ nhạy insulin s của bệnh nhân ảo: s = max(0,3; min(1,15; 1,12 − 1,5·r − 0,012·max(0; BMI − 25)));
- **Thư ký báo cáo** vẽ biểu đồ xác suất và yếu tố tác động; giao diện nhận `payload` gồm xác suất, yếu tố tác động, what-if để hiển thị thẻ giải thích.

Mô hình còn được gọi lại ở các chức năng khác: `POST /api/whatif` chạy mô hình hai lần (hồ sơ gốc và hồ sơ đã sửa) để cho biết "giảm cân, bỏ thuốc thì nguy cơ đổi bao nhiêu"; agent phân loại dùng r để xếp hàng đợi.

![Hình 3.2. Trình tự trao đổi giữa các agent trong một lượt hội chẩn: mũi tên liền là lời mời của coordinator, mũi tên đứt là kết quả trả về.](../../../figures/project01/consult_sequence.png){w=16}

:::question 45
Explain how your Deep Learning diabetes prediction model is integrated into the Multi-Agent System. Which agent invokes the prediction model? How is the prediction result communicated to other agents? (Mô hình học sâu được tích hợp vào hệ đa agent thế nào? Agent nào gọi mô hình? Kết quả được truyền cho các agent khác ra sao?)
:::

:::answer
**Trả lời ngắn.** Mô hình MLP được bọc thành agent **Bác sĩ dữ liệu** (lớp `DLAgent`, `dl_agent.py`). Agent điều phối **Bác sĩ trưởng** gọi nó ở bước đầu của mỗi lượt hội chẩn (`Clinic.patient()` → `self.dl.predict(prof)`); kết quả là một từ điển được điều phối chuyển tiếp cho các agent sau và ghi thành sự kiện.

**Cách tích hợp.** Trọng số huấn luyện bằng PyTorch được xuất sang `dl_model.npz` (kèm μ, σ chuẩn hóa và hệ số quyết định). Máy chủ nạp một lần khi khởi động; mỗi dự đoán chỉ là phép nhân ma trận NumPy, mất khoảng {{v:p.lat.predictor.p50}} ms.

**Nội dung kết quả.** `risk` (ba xác suất), `label`, `risk_index` r = p_TĐ + 0,5·p_tiền, `bmi`, `drivers` (đặc trưng đẩy nguy cơ lên/xuống) và `what_if` (thói quen nào giảm nguy cơ nhiều nhất).

**Truyền cho agent khác** (Hình 3.2):
- Hộ lý an toàn: dùng r và P(tiểu đường) cho luật R10;
- Bác sĩ trưởng: quy r thành mức cơ sở (dưới 0,10 thấp, dưới 0,25 trung bình);
- Bác sĩ phản biện: so mức với đường huyết và triệu chứng, gọi lại mô hình với cân nặng ±5 kg để thử độ nhạy; khi mâu thuẫn, Bác sĩ dữ liệu tham gia tranh luận và thừa nhận nó không thấy đường huyết;
- Thủ thư tri thức: chọn thêm nút KG theo xác suất từng lớp;
- Huấn luyện viên: suy độ nhạy insulin của bệnh nhân ảo từ r và BMI;
- Thư ký báo cáo và giao diện: nhận `payload` để vẽ xác suất, yếu tố tác động.

**Nguyên tắc quyết định.** Kết quả mô hình chỉ là một ý kiến: luật nguy hiểm và số đo trực tiếp có quyền nâng mức cuối, mô hình không được hạ. Trong thử nghiệm, luật đã nâng mức so với mô hình ở {{v:p.co.rules_raised}}/{{v:p.co.n}} lượt và phản biện nâng thêm ở {{v:p.co.escalated}} lượt (Mục 6.4).
:::

## 3.5. Luồng thực thi khi người dùng hỏi về tiểu đường

Hệ thống có hai luồng phục vụ hai kiểu tương tác.

**Luồng hội chẩn** (người dùng gửi hồ sơ, `POST /api/consult`) đã mô tả ở Hình 3.2: điều phối → dự đoán → tra tri thức → luật → phản biện → huấn luyện viên → báo cáo → kết luận.

**Luồng hỏi đáp** (người dùng gõ câu hỏi tự do ở tab Hỏi bác sĩ, `POST /api/ask`) đi qua các bước trong Hình 3.3. Ở luồng này, hàm `AskEngine.ask()` đóng vai coordinator; không có lớp "agent điều phối" riêng.

![Hình 3.3. Luồng xử lý một câu hỏi tự do: các chốt chặn (đỏ), truy hồi tri thức từ KG và kho tài liệu (xanh lục), sinh câu trả lời (tím).](../../../figures/project01/ask_flow.png){w=16}

1. **Làm sạch và chặn an toàn.** Câu hỏi được cắt tối đa 400 ký tự. Biểu thức chính quy phát hiện dấu hiệu cấp cứu (hôn mê, co giật, khó thở...) và câu hỏi chẩn đoán, liều thuốc cá nhân ("tôi có bị tiểu đường không", "tiêm bao nhiêu insulin"); các câu này bị từ chối ngay, kèm hướng dẫn gọi cấp cứu hoặc gặp bác sĩ.
2. **Truy hồi tri thức.** Thuật ngữ tiếng Việt được đổi sang từ khóa tiếng Anh bằng bảng thuật ngữ; câu hỏi được khớp với nút KG, mở rộng một bước bằng Cypher trên Neo4j, rồi chấm điểm BM25 + vector MiniLM + điểm cộng cho đoạn bằng chứng của nút, hợp nhất bằng RRF (Chương 4).
3. **Ngưỡng liên quan.** Nếu đoạn tốt nhất không đủ liên quan (cosine dưới 0,30), hệ thống từ chối "không tìm thấy tài liệu đủ liên quan" thay vì đoán.
4. **Sinh câu trả lời.** Nếu được bật, Qwen2.5-1.5B (bản int8, chạy trên máy) viết câu trả lời từ ba đoạn tìm được trong tối đa 60 giây; câu trả lời phải qua **kiểm tra bám nguồn** (ít nhất 70% từ khóa có trong tài liệu, mọi con số phải xuất hiện trong tài liệu). Không đạt, quá giờ hoặc không bật Qwen thì dùng chế độ **trích nguyên văn** các câu liên quan nhất.
5. **Trả lời.** Câu trả lời kèm số trích dẫn [1], [2], [3], đường dẫn nguồn, ghi chú cách xử lý và lời nhắc "chỉ để học tập, không thay thế bác sĩ". Nếu người dùng gửi kèm hồ sơ, câu mở đầu nhắc lại tuổi, BMI để định hướng, nhưng mô hình dự đoán **không** được gọi trong luồng này.

:::question 48
Describe the complete execution flow of your Multi-Agent System when a user asks a question about diabetes. Explain the roles of the coordinator agent, prediction agent, knowledge retrieval agent, and response agent, if these components are present in your implementation. (Mô tả luồng thực thi đầy đủ khi người dùng hỏi về tiểu đường; vai trò của agent điều phối, dự đoán, truy hồi tri thức và trả lời nếu có.)
:::

:::answer
**Trả lời ngắn.** Hệ thống có hai luồng. Hỏi bằng **hồ sơ** đi qua đủ bốn vai trò; hỏi bằng **câu hỏi tự do** đi qua điều phối, truy hồi tri thức và trả lời, còn mô hình dự đoán không được gọi.

**Luồng hội chẩn **(`POST /api/consult`, Hình 3.2).
- *Điều phối*: Bác sĩ trưởng (`Clinic.consult`) giao việc theo thứ tự và quyết định mức cuối.
- *Dự đoán*: Bác sĩ dữ liệu (MLP) trả ba xác suất và chỉ số nguy cơ r.
- *Truy hồi tri thức*: Thủ thư tri thức chọn nút KG liên quan hồ sơ, lấy tối đa 3 đoạn tài liệu có URL.
- Hộ lý an toàn chạy 10 luật; Bác sĩ phản biện kiểm tra chéo và có thể nâng mức sau tối đa 2 vòng; Huấn luyện viên gợi ý một ngày; Thư ký vẽ hình, bảng.
- *Trả lời*: Bác sĩ trưởng ghép tiêu đề theo mức, lời khuyên, trích dẫn thành sự kiện `final`; giao diện phát lại cả cuộc hội chẩn.

**Luồng hỏi đáp **(`POST /api/ask`, Hình 3.3).
1. *Điều phối*: `AskEngine.ask()` làm sạch câu hỏi, chặn câu cấp cứu và câu hỏi chẩn đoán/liều thuốc cá nhân.
2. *Truy hồi tri thức*: dịch thuật ngữ Việt–Anh, khớp nút KG và mở rộng bằng Cypher trên Neo4j, chấm BM25 + vector + điểm cộng KG, hợp nhất RRF; không đủ liên quan thì từ chối.
3. *Trả lời*: Qwen2.5-1.5B viết lại từ 3 đoạn và phải qua kiểm tra bám nguồn; nếu không đạt thì trích nguyên văn. Kèm [n], URL và lời nhắc không thay thế bác sĩ.
4. *Dự đoán*: không dùng; hồ sơ (nếu có) chỉ để cá nhân hóa câu mở đầu.

**Số liệu.** Hội chẩn đầy đủ qua HTTP mất trung vị {{v:p.e2e.consult50}} ms; một câu hỏi ở chế độ trích đoạn mất {{v:p.e2e.ask50}} ms (Mục 6.5). Tích hợp mô hình dự đoán vào luồng hỏi đáp (ví dụ trả lời "nguy cơ của tôi thế nào") là hướng phát triển, chưa cài đặt.
:::

## 3.6. Vết thực thi của ba ca: thường, khẩn và dữ liệu lỗi

Ba ca dưới đây được chạy bằng `python -m project01.report.cases`; vết lưu ở `results/project01/cases.json`.

**Ca thường.** Bác Minh, 52 tuổi, huyết áp cao, ít vận động, không có số đo đường huyết. Hồ sơ được đổi thành vectơ 17 số `{{v:p.case.normal.vector}}` (thứ tự như Bảng 2.2) rồi đi qua sáu agent.

Bảng 3.2. Vết thực thi ca thường (rút gọn, bỏ các lượt giao việc).
{{t:p.case.normal}}

Mô hình ước lượng xác suất tiểu đường {{v:p.case.normal.pd}}, chỉ số nguy cơ {{v:p.case.normal.r}}, kết luận mức **{{v:p.case.normal.level}}**. Không luật nào kích hoạt. Phản biện chỉ ghi chú độ bất định vì hai lớp đầu có xác suất gần nhau.

**Ca khẩn.** Anh Tuấn, 47 tuổi, tự thấy khỏe và có vận động, nhưng đường huyết đói 290 mg/dL kèm khát, tiểu nhiều, mệt.

Bảng 3.3. Vết thực thi ca khẩn (rút gọn, bỏ các lượt giao việc).
{{t:p.case.urgent}}

Đây là ca cho thấy giá trị của hệ đa agent. Mô hình học sâu không có đường huyết trong đầu vào nên chỉ ước lượng {{v:p.case.urgent.pd}}; nếu dùng một mình, nó sẽ bỏ sót. Luật R1 bắt được số đo nguy hiểm, phản biện nêu mâu thuẫn, Thủ thư trích tài liệu, và mức cuối là **{{v:p.case.urgent.level}}** kèm lời khuyên đi khám trong ngày. Ca này cũng lộ một điểm yếu: Huấn luyện viên vẫn đưa ra lịch sinh hoạt từ mô phỏng, trong đó có bữa ăn nhẹ có đường, dù đường huyết đang rất cao. Lịch này không phù hợp cho ca khẩn; bản sau cần cho luật mức nguy hiểm chặn agent Huấn luyện viên (mục 7.4).

**Dữ liệu lỗi.** Hồ sơ có tuổi ghi bằng chữ "năm mươi" bị chặn ngay ở bước chuẩn hóa: `{{v:p.case.bad.error}}`. Không agent nào được gọi; máy chủ trả mã 400 kèm thông báo.

Bảng 3.4. Thời gian xử lý của từng agent trong hai ca (mili giây).
{{t:p.case.timing}}

## 3.7. Các quyết định thiết kế và lý do

Bảng 3.5. Quyết định thiết kế, lý do và cái giá phải trả.
| Quyết định | Phương án khác | Vì sao chọn | Cái giá |
|---|---|---|---|
| Điều phối tập trung | đấu thầu phi tập trung, phân cấp nhiều tầng | cần một nơi chịu trách nhiệm cuối cùng; thứ tự các bước phụ thuộc nhau | coordinator hỏng thì cả luồng dừng |
| Luật an toàn được ghi đè mô hình | để mô hình tự quyết | bỏ sót người bệnh nguy hiểm hơn báo động nhầm; luật giải thích được | số báo động tăng |
| Phản biện chỉ giữ hoặc nâng mức | cho phép hạ mức | không để một lập luận sai làm mất cảnh báo | nghiêng về thận trọng |
| KG và tài liệu trong Neo4j, có bản dự phòng `kg.json` | chỉ dùng tệp; dùng thêm một cơ sở dữ liệu vector | truy vấn nhiều bước bằng Cypher, truy vết nguồn; vẫn chạy khi Neo4j tắt | phải giữ hai bản khớp nhau |
| Trích nguyên văn là mặc định, Qwen là tùy chọn | luôn sinh bằng mô hình ngôn ngữ | không bịa, trả lời nhanh trên CPU | câu trả lời kém tự nhiên |
| MLP viết suy luận bằng NumPy | nạp PyTorch khi phục vụ | khởi động nhanh, không cần thư viện nặng | phải tự kiểm tra khớp với bản huấn luyện |
