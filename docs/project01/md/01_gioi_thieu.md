# CHƯƠNG 1. GIỚI THIỆU VÀ BÀI TOÁN

## 1.1. Bối cảnh

Đái tháo đường (tiểu đường) là bệnh mạn tính tiến triển âm thầm: nhiều người sống nhiều năm với đường huyết cao hoặc tiền tiểu đường mà không biết, đến khi xuất hiện biến chứng ở mắt, thận, tim mạch hay bàn chân mới đi khám [@idf2025atlas; @tabak2012prediabetes]. Nghiên cứu Diabetes Prevention Program cho thấy thay đổi lối sống ở người tiền tiểu đường làm giảm đáng kể tỉ lệ chuyển thành tiểu đường típ 2 [@dpp2002]. Vì vậy, một công cụ giúp người dân **tự nhận biết nguy cơ sớm**, **hiểu đúng kiến thức có nguồn gốc** và **được nhắc đi xét nghiệm đúng lúc** có giá trị thực tế, với điều kiện công cụ đó minh bạch về giới hạn của mình và không thay thế bác sĩ.

Một công cụ như vậy phải làm nhiều việc rất khác nhau cùng lúc. Ước lượng nguy cơ từ thói quen và bệnh nền là bài toán **học từ dữ liệu**; giải thích "vì sao" và "nên làm gì" cần **tri thức y khoa có nguồn**; phát hiện dấu hiệu nguy hiểm cần **luật cố định** mà không mô hình thống kê nào được phép vượt qua; gợi ý sinh hoạt hằng ngày là bài toán **ra quyết định tuần tự**. Mỗi việc hợp với một kỹ thuật trí tuệ nhân tạo riêng. Đó là lý do đề tài chọn kiến trúc **hệ đa agent** (Multi-Agent System – MAS): mỗi agent đảm nhận một chuyên môn, một agent điều phối ghép các ý kiến lại thành lời tư vấn cuối cùng [@wooldridge2009mas].

## 1.2. Bài toán và mục tiêu

Đề tài "Multi-Agent Development for Diabetes" xây dựng **Phòng khám AI**: một ứng dụng web chạy trên máy cá nhân, trong đó người dùng nhập hồ sơ sức khỏe (tuổi, chiều cao, cân nặng, bệnh nền, thói quen, đường huyết nếu có, triệu chứng) hoặc đặt câu hỏi tự do về bệnh tiểu đường. Đầu ra gồm:

- mức nguy cơ tham khảo (thấp, trung bình, cao) kèm xác suất của ba lớp *không tiểu đường*, *tiền tiểu đường*, *tiểu đường*;
- cảnh báo an toàn khi có dấu hiệu nguy hiểm và lời khuyên đi xét nghiệm xác nhận;
- đoạn trích nguyên văn từ tài liệu của NIDDK, CDC, MedlinePlus kèm đường dẫn nguồn;
- gợi ý một ngày sinh hoạt trong môi trường mô phỏng và báo cáo có hình, bảng, xuất được PDF.

Mục tiêu kỹ thuật cụ thể:

1. Huấn luyện mô hình học sâu dự đoán nguy cơ tiểu đường trên dữ liệu **mới nhất** (khảo sát CDC BRFSS 2025) và kiểm định trên một năm khác (BRFSS 2024).
2. Xây dựng tri thức tiểu đường dạng **Knowledge Graph trên Neo4j** và cơ chế **RAG** truy hồi tài liệu có trích dẫn.
3. Thiết kế hệ đa agent có bộ điều phối, cơ chế ưu tiên an toàn và agent phản biện kiểm tra chéo kết luận của mô hình.
4. Triển khai thành ứng dụng chạy được (máy chủ HTTP, giao diện web 3D) và **đánh giá định lượng** từng thành phần lẫn toàn hệ thống: chất lượng mô hình, truy hồi, câu trả lời, phối hợp agent, độ trễ và độ tin cậy.

## 1.3. Phạm vi và nguyên tắc

Hệ thống là **sản phẩm học tập**, không phải thiết bị y tế. Ba nguyên tắc được giữ xuyên suốt:

- **Không chẩn đoán.** Mô hình chỉ ước lượng nguy cơ theo dân số khảo sát; mọi kết luận "cao" đều kèm lời khuyên xét nghiệm A1C hoặc đường huyết lúc đói tại cơ sở y tế theo tiêu chuẩn của Hiệp hội Đái tháo đường Hoa Kỳ [@ada2025standards].
- **An toàn được ưu tiên hơn thống kê.** Luật an toàn và số đo trực tiếp (đường huyết) có quyền nâng mức nguy cơ, mô hình học máy không có quyền hạ mức khi luật đã cảnh báo.
- **Phân biệt rõ đã cài đặt và đề xuất.** Báo cáo chỉ mô tả là "đã cài đặt" những gì chạy được và có số đo; các ý tưởng chưa làm được ghi riêng ở Chương 7.

## 1.4. Cấu trúc báo cáo

Chương 2 trình bày dữ liệu BRFSS 2025 và mô hình học sâu dự đoán nguy cơ, kèm so sánh với hai ứng dụng dự báo giá cổ phiếu và giá nhà. Chương 3 mô tả kiến trúc hệ đa agent, vai trò từng agent và luồng thực thi. Chương 4 trình bày Knowledge Graph trên Neo4j và RAG. Chương 5 mô tả triển khai và một kịch bản demo đầy đủ. Chương 6 đánh giá toàn hệ thống. Chương 7 phân tích giới hạn, rủi ro, bảo mật và hướng phát triển. Phụ lục hướng dẫn tái lập.
