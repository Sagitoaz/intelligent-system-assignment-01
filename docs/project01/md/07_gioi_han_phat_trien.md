# CHƯƠNG 7. GIỚI HẠN, RỦI RO, BẢO MẬT VÀ HƯỚNG PHÁT TRIỂN

## 7.1. Giới hạn của mô hình dự đoán và của tri thức

**Giới hạn y khoa của mô hình.** Mô hình học từ câu trả lời khảo sát qua điện thoại, không có xét nghiệm; nhãn là "đã được bác sĩ chẩn đoán", nên người mắc bệnh chưa phát hiện bị coi là khỏe. Mô hình vì vậy chỉ ước lượng **nguy cơ theo dân số**, không thể chẩn đoán: chẩn đoán tiểu đường cần A1C ≥ 6,5%, đường huyết lúc đói ≥ 126 mg/dL, nghiệm pháp dung nạp glucose hoặc đường huyết ngẫu nhiên ≥ 200 mg/dL kèm triệu chứng, và được bác sĩ xác nhận [@ada2025standards]. Recall lớp tiền tiểu đường chỉ {{v:p.dl.recall_pre}}; xác suất chưa được hiệu chuẩn; cảnh báo "nguy cơ cao" có {{v:p.dl.false_alarm}} người không bệnh bị báo nhầm; người trẻ bị bỏ sót nhiều hơn (Mục 6.2).

**Tính đại diện của dữ liệu.** BRFSS là dân số trưởng thành Hoa Kỳ; người Việt Nam có phân bố BMI, chế độ ăn và ngưỡng BMI nguy cơ khác. Mô hình chưa được kiểm chứng trên dữ liệu Việt Nam, nên **không được dùng để ra quyết định lâm sàng** cho người Việt. Phân tích trên ca đầy đủ đã loại {{v:p.dl.dropped}} dòng thiếu dữ liệu; nhóm hay bỏ trống câu hỏi thu nhập có thể khác nhóm còn lại.

**Tri thức.** Lõi KG do nhóm biên soạn, nhỏ ({{v:p.neo.nodes}} khái niệm) và chưa được chuyên gia y khoa thẩm định; kho tài liệu là tiếng Anh, câu trả lời trích nguyên văn chưa được dịch. Điểm cộng từ KG chưa cải thiện thứ hạng truy hồi (Mục 4.2). Mô hình sinh Qwen 1,5 tỉ tham số chạy chậm trên CPU và làm theo chỉ dẫn chưa ổn định, nên chỉ là tùy chọn.

**Kiến trúc.** Các agent chạy trong một tiến trình, phối hợp đồng bộ theo kịch bản cố định do coordinator quyết định; agent không tự lập kế hoạch, không thương lượng, không học từ kết quả của nhau. Mô phỏng 24 giờ của huấn luyện viên RL là mô hình đồ chơi, không phải mô hình sinh lý đã kiểm định.

## 7.2. Rủi ro

Bảng 7.1. Các rủi ro chính và biện pháp đã có hoặc cần bổ sung.

| Rủi ro | Hậu quả | Biện pháp đã cài đặt | Cần bổ sung |
|---|---|---|---|
| Âm tính giả (bỏ sót người bệnh) | Người dùng yên tâm sai, trì hoãn khám | Luật an toàn và phản biện được quyền nâng mức; lời nhắc tầm soát định kỳ cả khi nguy cơ thấp | Thử nghiệm với số đo thật, ngưỡng theo nhóm tuổi |
| Dương tính giả | Lo lắng, quá tải khám | Mọi cảnh báo đều là "nên xét nghiệm xác nhận", không phải kết luận bệnh | Hiệu chuẩn xác suất, trình bày khoảng tin cậy |
| Câu trả lời sai hoặc bịa | Hướng dẫn sai về điều trị | Chặn câu hỏi liều thuốc và chẩn đoán cá nhân, ngưỡng liên quan, kiểm tra bám nguồn, trích nguyên văn có URL | Bác sĩ duyệt kho tri thức, đánh giá câu trả lời bởi chuyên gia |
| Tình huống cấp cứu | Chậm xử trí | Phát hiện từ khóa cấp cứu, hướng dẫn gọi 115 ngay | Luật cấp cứu đầy đủ hơn, kiểm thử với nhiều cách diễn đạt |
| Thiên lệch giữa các nhóm | Nhóm yếu thế bị bỏ sót | Tab Độ tin cậy công bố chênh lệch theo tuổi, giới, thu nhập | Huấn luyện lại có ràng buộc công bằng, dữ liệu Việt Nam |
| Người dùng tin quá mức | Thay thế việc gặp bác sĩ | Lời nhắc "chỉ để học tập, không thay thế bác sĩ" ở mọi kết quả | Thiết kế giao diện nhấn mạnh hành động "đi khám" |
| Dữ liệu nguồn thay đổi | Tri thức lỗi thời | Ghi nguồn, ngày truy cập; KG dựng lại bằng script | Lịch cập nhật định kỳ, theo dõi phiên bản tài liệu |

## 7.3. Bảo mật và quyền riêng tư

Hồ sơ sức khỏe là **dữ liệu cá nhân nhạy cảm** theo Nghị định 13/2023/NĐ-CP và Luật Bảo vệ dữ liệu cá nhân [@vn_nd13_2023; @vn_pdpl2025]; hướng dẫn của WHO về AI trong y tế cũng nhấn mạnh quyền riêng tư, minh bạch và trách nhiệm giải trình [@who2021ethics]. Trạng thái hiện tại:

- **Đã có**: máy chủ chỉ lắng nghe trên máy cục bộ (127.0.0.1, ::1); không lưu hồ sơ xuống đĩa (mỗi yêu cầu xử lý trong bộ nhớ rồi trả về); kiểm tra và kẹp dữ liệu vào, giới hạn độ dài câu hỏi, giới hạn kích thước báo cáo PDF; truy vấn Cypher dùng tham số (`$ids`) thay vì ghép chuỗi, tránh chèn mã; mật khẩu Neo4j và khóa dịch vụ đọc từ biến môi trường hoặc tệp bị loại khỏi git; kết nối Aura bắt buộc TLS có xác thực chứng chỉ; mô hình ngôn ngữ chạy cục bộ nên câu hỏi không gửi ra dịch vụ bên ngoài.
- **Chưa có**: xác thực và phân quyền người dùng, HTTPS cho truy cập từ xa, nhật ký kiểm toán có ẩn danh hóa, giới hạn tần suất yêu cầu, chính sách đồng ý sử dụng dữ liệu. Khi mở rộng sang mô hình ngôn ngữ đọc tài liệu từ nguồn ngoài, cần phòng **chèn lệnh gián tiếp** (indirect prompt injection) qua nội dung tài liệu [@greshake2023injection; @owasp2025llm].

## 7.4. Hướng phát triển

Các đề xuất dưới đây **chưa được cài đặt**:

1. **Kiến trúc và phối hợp agent.** Tách agent thành dịch vụ độc lập giao tiếp qua hàng đợi thông điệp hoặc giao thức chuẩn (A2A, MCP) [@google2025a2a; @mcp2025spec] để chạy song song và mở rộng; cho coordinator lập kế hoạch động (chỉ gọi agent cần thiết, ví dụ không vẽ hình khi chỉ hỏi nhanh); thay quy tắc ưu tiên cố định bằng **mô hình tin cậy** giữa các agent, trong đó trọng số ý kiến của mỗi agent được cập nhật theo lịch sử đúng sai, theo hướng mô hình tin cậy kết hợp cho hệ đa agent của Nguyễn và Trần [@nguyen2013trust; @nguyen2012liars]; nối mô hình dự đoán vào luồng hỏi đáp để trả lời câu "nguy cơ của tôi thế nào".
2. **Mô hình.** Hiệu chuẩn xác suất (Platt, isotonic), thử cây tăng cường và mô hình nền tảng cho dữ liệu bảng [@hollmann2025], bổ sung dữ liệu có xét nghiệm (NHANES có HbA1c, đường huyết lúc đói [@cdc_nhanes2023]) để ước lượng cả bệnh chưa được chẩn đoán; thu thập và kiểm định trên dữ liệu Việt Nam.
3. **Chất lượng tri thức.** Mở rộng KG từ nguồn chuẩn (MeSH, PrimeKG, hướng dẫn của Bộ Y tế Việt Nam), có quy trình bác sĩ duyệt từng khái niệm và quan hệ; dịch kho tài liệu sang tiếng Việt có kiểm duyệt; đánh giá câu trả lời bởi chuyên gia với bộ câu hỏi lớn hơn; tận dụng KG để trả lời câu hỏi quan hệ (đa bước) thay vì chỉ cộng điểm xếp hạng.
4. **Bảo mật và triển khai.** Đóng gói Docker cho máy chủ, Neo4j và mô hình; triển khai sau cổng HTTPS có đăng nhập, phân quyền, nhật ký kiểm toán; giám sát độ trễ, tỉ lệ lỗi và trôi dữ liệu theo thời gian [@kreuzberger2023; @sculley2015]; chuyển phần vẽ hình sang trình duyệt để giảm độ trễ.

Bảng 7.2. Thứ tự ưu tiên của các cải tiến.
| Giai đoạn | Việc cần làm | Vì sao trước |
|---|---|---|
| Ngắn hạn (dưới 3 tháng) | luật mức nguy hiểm chặn lịch sinh hoạt của Huấn luyện viên (mục 3.6); hiệu chuẩn xác suất; hiển thị thẳng kết quả Cypher cho câu hỏi liệt kê (thuốc nào, gen nào) | sửa điểm yếu đã quan sát được, ít rủi ro |
| Trung hạn (3–12 tháng) | mở rộng KG từ nguồn chuẩn có bác sĩ duyệt; tài liệu tiếng Việt; đăng nhập, phân quyền, HTTPS | điều kiện để người ngoài nhóm dùng thử |
| Dài hạn (trên 1 năm) | tách agent thành dịch vụ dùng A2A, MCP; mô hình tin cậy giữa các agent; kiểm định trên dữ liệu Việt Nam | cần dữ liệu và hợp tác y tế |

:::question 51
Discuss the limitations and potential risks of your diabetes Multi-Agent System. How would you improve the architecture, agent coordination, knowledge quality, security, and deployment in a future version? (Thảo luận giới hạn và rủi ro của hệ thống; cải tiến kiến trúc, phối hợp agent, chất lượng tri thức, bảo mật và triển khai trong phiên bản sau.)
:::

:::answer
**Giới hạn.**
- *Mô hình*: học từ khảo sát tự khai, không có xét nghiệm → chỉ ước lượng nguy cơ, không chẩn đoán; recall tiền tiểu đường {{v:p.dl.recall_pre}}; xác suất chưa hiệu chuẩn; {{v:p.dl.false_alarm}} người không bệnh bị cảnh báo nhầm; dữ liệu Mỹ, chưa kiểm chứng cho người Việt.
- *Tri thức*: KG nhỏ ({{v:p.neo.nodes}} khái niệm) chưa được chuyên gia duyệt; tài liệu tiếng Anh; điểm cộng KG chưa cải thiện xếp hạng.
- *Kiến trúc*: một tiến trình, kịch bản điều phối cố định, agent không tự lập kế hoạch hay học từ nhau; mô phỏng RL là mô hình đồ chơi.

**Rủi ro** (Bảng 7.1): bỏ sót người bệnh, báo động giả, câu trả lời sai về điều trị, xử trí chậm tình huống cấp cứu, thiên lệch giữa nhóm tuổi/giới, người dùng tin quá mức, lộ dữ liệu sức khỏe. Biện pháp đã có: luật an toàn và phản biện được quyền nâng mức, chặn câu hỏi liều thuốc/chẩn đoán và hướng dẫn cấp cứu, ngưỡng liên quan và kiểm tra bám nguồn, trích dẫn URL, lời nhắc không thay thế bác sĩ, máy chủ chỉ chạy cục bộ và không lưu hồ sơ.

**Cải tiến cho phiên bản sau** (chưa cài đặt):
1. *Kiến trúc*: tách agent thành dịch vụ độc lập qua hàng đợi thông điệp hoặc giao thức A2A/MCP, chạy song song; đóng gói Docker.
2. *Phối hợp*: điều phối động theo nhu cầu; thay quy tắc ưu tiên cố định bằng mô hình tin cậy giữa các agent cập nhật theo lịch sử đúng sai [@nguyen2013trust]; đưa mô hình dự đoán vào luồng hỏi đáp.
3. *Tri thức*: mở rộng KG từ MeSH, PrimeKG, hướng dẫn của Bộ Y tế; bác sĩ duyệt; dịch tài liệu tiếng Việt; đánh giá câu trả lời bởi chuyên gia; thêm dữ liệu có xét nghiệm (NHANES) và dữ liệu Việt Nam cho mô hình; hiệu chuẩn xác suất.
4. *Bảo mật*: đăng nhập, phân quyền, HTTPS, nhật ký kiểm toán ẩn danh, giới hạn tần suất, tuân thủ Nghị định 13/2023/NĐ-CP và Luật Bảo vệ dữ liệu cá nhân; phòng chèn lệnh gián tiếp khi dùng mô hình ngôn ngữ.
5. *Triển khai*: máy chủ sau cổng HTTPS, giám sát độ trễ, tỉ lệ lỗi, trôi dữ liệu; vẽ hình phía trình duyệt để giảm độ trễ (hiện chiếm {{v:p.lat.report_share}} thời gian hội chẩn).

**Nguyên tắc không đổi**: hệ thống là công cụ hỗ trợ sàng lọc và giáo dục sức khỏe; mọi quyết định chẩn đoán và điều trị thuộc về bác sĩ dựa trên xét nghiệm.
:::
