# CHƯƠNG 1. TỔNG QUAN VỀ TRÍ TUỆ NHÂN TẠO VÀ HỆ THỐNG THÔNG MINH

## 1.1. Trí tuệ nhân tạo là gì?

Năm 1950, Alan Turing mở đầu bài báo "Computing Machinery and Intelligence" bằng câu hỏi "Máy móc có thể suy nghĩ không?". Vì "suy nghĩ" khó định nghĩa, ông đề xuất một phép thử: nếu qua trao đổi bằng văn bản, người hỏi không phân biệt được đâu là máy, đâu là người, thì có thể coi máy đã hành xử thông minh [@turing1950]. Năm năm sau, cụm từ "artificial intelligence" lần đầu xuất hiện trong đề xuất hội thảo Dartmouth của McCarthy, Minsky, Rochester và Shannon [@mccarthy1955].

Ngày nay, giáo trình phổ biến nhất của ngành định nghĩa AI theo bốn hướng: máy suy nghĩ như người, hành động như người, suy nghĩ hợp lý và hành động hợp lý; hướng được dùng rộng rãi nhất là xem AI như một **agent hợp lý** (rational agent) – hệ thống nhận thông tin từ môi trường và chọn hành động tốt nhất theo mục tiêu đã đặt [@russell2021]. Trong AI có hai nhánh con quen thuộc. **Học máy** (machine learning – ML) là cách xây dựng hệ thống thông minh bằng cách cho máy học từ dữ liệu thay vì viết sẵn mọi quy tắc. **Học sâu** (deep learning – DL) là nhánh của học máy dùng mạng nơ-ron nhiều tầng, tự học ra các đặc trưng từ dữ liệu thô [@goodfellow2016].

Có thể phân biệt ba cách tiếp cận qua bài toán sàng lọc bệnh tiểu đường. Cách "AI cổ điển" mời chuyên gia viết ra các quy tắc *nếu – thì* ("nếu HbA1c từ 6,5% trở lên thì nghi tiểu đường"). Cách "học máy" đưa cho máy hàng trăm nghìn hồ sơ khảo sát đã biết kết quả để máy tự tìm ra quy luật kết hợp giữa tuổi, chỉ số khối cơ thể, huyết áp và tình trạng bệnh. Cách "học sâu" đi xa hơn: máy tự học cả việc nên chú ý đến đặc điểm nào, kể cả từ dữ liệu thô như ảnh chụp võng mạc hay chuỗi thời gian. Các chương 2–4 lần lượt trình bày các cách tiếp cận này; Chương 5 và Chương 7 quay lại với tri thức tường minh và agent, nhưng ở quy mô và năng lực mới.

Các hệ thống hiện nay đều là **AI hẹp**: giỏi một nhóm nhiệm vụ cụ thể như nhận dạng ảnh, dịch thuật hay chấm điểm tín dụng. AI tổng quát, có năng lực ngang con người trên mọi nhiệm vụ, vẫn là mục tiêu nghiên cứu và chủ đề tranh luận.

## 1.2. Giai đoạn hình thành và lạc quan (1943–1969)

Mốc khởi đầu thường được nhắc đến là mô hình nơ-ron nhân tạo của McCulloch và Pitts năm 1943: một nơ-ron được mô tả như một phép toán logic, "bật" khi tổng tín hiệu đầu vào vượt ngưỡng [@mcculloch1943]. Mùa hè năm 1956, hội thảo Dartmouth quy tụ những người sáng lập ngành với tham vọng mô tả mọi khía cạnh của trí thông minh chính xác đến mức máy có thể mô phỏng [@mccarthy1955]. Năm 1958, Rosenblatt công bố **perceptron**, mô hình đầu tiên tự điều chỉnh trọng số từ ví dụ để phân loại [@rosenblatt1958]. Năm 1966, chương trình hội thoại ELIZA của Weizenbaum khiến nhiều người dùng tin rằng máy "hiểu" họ, dù thực chất nó chỉ khớp mẫu câu và lặp lại từ khóa [@weizenbaum1966].

Những thành công ban đầu tạo ra làn sóng lạc quan: nhiều nhà nghiên cứu dự đoán máy sẽ đạt trí thông minh như người chỉ trong một thế hệ. Bài học đầu tiên của lịch sử AI nằm ở đây: thành công trên các bài toán "đồ chơi" thường bị ngoại suy quá mức sang thế giới thực.

## 1.3. Hệ chuyên gia và hai "mùa đông AI" (1969–1993)

Năm 1969, cuốn sách *Perceptrons* của Minsky và Papert chứng minh perceptron một lớp không thể học những quan hệ đơn giản như phép XOR [@minsky1969]. Năm 1973, báo cáo Lighthill gửi Hội đồng Nghiên cứu Khoa học Anh kết luận AI chưa đạt được các hứa hẹn ban đầu [@lighthill1973]. Kinh phí bị cắt giảm mạnh ở cả Anh và Mỹ, mở ra **mùa đông AI** thứ nhất, kéo dài khoảng từ giữa những năm 1970 đến đầu những năm 1980.

AI hồi sinh nhờ **hệ chuyên gia**: tri thức của chuyên gia được mã hóa thành các quy tắc *nếu – thì*. MYCIN (Đại học Stanford) tư vấn chẩn đoán nhiễm trùng máu và kê kháng sinh [@shortliffe1976]; hệ R1/XCON giúp hãng DEC cấu hình máy tính VAX theo đơn đặt hàng [@mcdermott1982]. Những năm 1980 chứng kiến làn sóng thương mại hóa, kể cả trong ngân hàng và bảo hiểm. Nhưng hệ chuyên gia sớm bộc lộ điểm yếu: tốn kém khi thu thập và bảo trì tri thức, "giòn" (brittle) trước tình huống nằm ngoài các quy tắc, và không tự học thêm được. Khi thị trường máy tính chuyên dụng cho AI sụp đổ năm 1987, mùa đông thứ hai bắt đầu và kéo dài tới đầu những năm 1990.

## 1.4. Học máy thống kê và sự trở lại của mạng nơ-ron (1986–2011)

Trong mùa đông, một số hướng đi quan trọng vẫn âm thầm phát triển. Năm 1986, Rumelhart, Hinton và Williams phổ biến thuật toán **lan truyền ngược** (backpropagation), cho phép huấn luyện mạng nơ-ron nhiều lớp và vượt qua giới hạn mà Minsky – Papert chỉ ra [@rumelhart1986]. LeCun và cộng sự phát triển mạng tích chập LeNet; hệ thống đọc séc dùng mạng này đã được triển khai thương mại và xử lý hàng triệu tờ séc ngân hàng mỗi ngày [@lecun1998]. Đây là một trong những ứng dụng học sâu thương mại đầu tiên.

Thập niên 1990–2000 là thời của **học máy thống kê**: máy vector hỗ trợ (SVM) [@cortes1995], rừng ngẫu nhiên [@breiman2001] và các phương pháp có nền tảng toán học chặt chẽ. Năm 1997 có hai sự kiện đáng chú ý. Siêu máy tính Deep Blue của IBM thắng nhà vô địch cờ vua thế giới Garry Kasparov, chủ yếu nhờ tìm kiếm quy mô lớn [@campbell2002]. Cùng năm, Hochreiter và Schmidhuber công bố LSTM, kiến trúc mạng hồi quy sẽ trở thành trọng tâm của Chương 4 [@hochreiter1997]. Năm 2006, Hinton và cộng sự chỉ ra cách huấn luyện hiệu quả mạng nhiều tầng [@hinton2006], làm sống lại thuật ngữ "học sâu". Năm 2009, bộ dữ liệu ImageNet với hơn một triệu ảnh có nhãn ra đời [@deng2009]. Dữ liệu lớn, sức mạnh tính toán của GPU và thuật toán tốt hơn trở thành ba trụ cột cho giai đoạn tiếp theo.

## 1.5. Kỷ nguyên học sâu (2012–2021)

Năm 2012, mạng tích chập AlexNet thắng cuộc thi ImageNet với tỉ lệ lỗi top-5 là 15,3%, trong khi đội xếp thứ hai có 26,2% [@krizhevsky2012]. Khoảng cách lớn đến mức cộng đồng thị giác máy tính gần như chuyển hẳn sang học sâu. Các năm sau đó liên tục có đột phá: mạng đối nghịch sinh dữ liệu (GAN) năm 2014 [@goodfellow2014gan]; ResNet với kết nối tắt cho phép huấn luyện mạng hơn 150 lớp [@he2016]; AlphaGo thắng kỳ thủ cờ vây hàng đầu Lee Sedol năm 2016 [@silver2016]; kiến trúc Transformer năm 2017 dựa hoàn toàn vào cơ chế chú ý (attention) [@vaswani2017], làm nền cho BERT [@devlin2019] và GPT-3 với 175 tỉ tham số [@brown2020]. Năm 2020–2021, AlphaFold 2 dự đoán cấu trúc protein với độ chính xác gần thực nghiệm [@jumper2021], cho thấy AI bắt đầu đóng góp trực tiếp vào khoa học.

## 1.6. AI tạo sinh, mô hình nền tảng và agent (2022–2026)

Ngày 30/11/2022, OpenAI ra mắt ChatGPT [@openai2022chatgpt] và đưa AI tạo sinh đến hàng trăm triệu người dùng. GPT-4 (2023) mở rộng sang đầu vào hình ảnh [@openai2023gpt4]. Từ cuối năm 2024, các **mô hình suy luận** được huấn luyện để "nghĩ" nhiều bước trước khi trả lời; DeepSeek-R1 (01/2025) cho thấy học tăng cường quy mô lớn có thể tự hình thành năng lực suy luận nhiều bước, và mô hình được công bố mở trọng số [@deepseek2025]. Tháng 7/2025, một phiên bản của Gemini Deep Think giải được 5/6 bài thi Olympic Toán quốc tế, đạt 35/42 điểm, tương đương huy chương vàng, chỉ bằng ngôn ngữ tự nhiên [@deepmind2025imo].

Giới khoa học cũng chính thức ghi nhận đóng góp của AI. Giải Nobel Vật lý 2024 được trao cho John Hopfield và Geoffrey Hinton vì những phát minh nền tảng cho học máy bằng mạng nơ-ron [@nobel2024physics]; Giải Nobel Hóa học 2024 được trao cho David Baker, Demis Hassabis và John Jumper, trong đó hai người sau được vinh danh nhờ AlphaFold [@nobel2024chemistry]. Giải Turing năm 2024, công bố ngày 05/3/2025, thuộc về Andrew Barto và Richard Sutton – những người đặt nền móng cho học tăng cường [@acm2025turing].

Song song với công nghệ là khung pháp lý. Đạo luật AI của Liên minh châu Âu (Quy định 2024/1689) là bộ luật toàn diện đầu tiên về AI trên thế giới [@euaiact2024]. Tại Việt Nam, sau Chiến lược quốc gia về AI năm 2021 [@vn_ai_strategy2021], Quốc hội thông qua Luật Trí tuệ nhân tạo ngày 10/12/2025, có hiệu lực từ 01/3/2026 [@vn_ai_law2025]. Tháng 2/2026, Hội nghị Thượng đỉnh Tác động AI tại New Delhi kết thúc với Tuyên bố New Delhi được 88 quốc gia và tổ chức tán thành [@newdelhi2026]. Về kỹ thuật, xu hướng nổi bật của giai đoạn 2024–2026 là **AI agent** (AI agent) tự lập kế hoạch và dùng công cụ, cùng sự trở lại của các kiến trúc hồi quy hiện đại như Mamba và xLSTM; hai chủ đề này được trình bày lần lượt ở Chương 7 và Chương 4.

Hình 1.1 và Bảng 1.1 tóm tắt các mốc chính; hai dải xám ở Hình 1.1 đánh dấu hai mùa đông AI.

![Hình 1.1. Dòng thời gian phát triển của AI (phía trên) và của AI trong y tế, tài chính (phía dưới); các mốc xếp theo thứ tự thời gian, khoảng cách giữa các mốc không theo tỉ lệ năm.](../../../figures/tieuluan/ch1_overview/ch1_timeline.png){w=16}

Bảng 1.1. Một số mốc phát triển tiêu biểu của AI và ý nghĩa của chúng.
| Năm | Sự kiện | Ý nghĩa |
|---|---|---|
| 1943 | Nơ-ron McCulloch–Pitts [@mcculloch1943] | Mô hình toán học đầu tiên của nơ-ron |
| 1950 | Phép thử Turing [@turing1950] | Đặt câu hỏi "máy có thể suy nghĩ không?" |
| 1956 | Hội thảo Dartmouth [@mccarthy1955] | Khai sinh ngành AI và thuật ngữ AI |
| 1958 | Perceptron [@rosenblatt1958] | Mô hình đầu tiên tự học trọng số từ ví dụ |
| 1974–1980 | Mùa đông AI thứ nhất [@lighthill1973] | Kỳ vọng vượt xa năng lực, kinh phí bị cắt |
| 1980–1987 | Hệ chuyên gia [@shortliffe1976; @mcdermott1982] | AI thương mại dựa trên luật *nếu – thì* |
| 1986 | Lan truyền ngược [@rumelhart1986] | Huấn luyện được mạng nhiều lớp |
| 1997 | Deep Blue; LSTM [@campbell2002; @hochreiter1997] | Máy thắng vua cờ; bộ nhớ dài cho chuỗi |
| 2012 | AlexNet [@krizhevsky2012] | Mở đầu kỷ nguyên học sâu |
| 2017 | Transformer [@vaswani2017] | Nền tảng của các mô hình ngôn ngữ lớn |
| 2022 | ChatGPT [@openai2022chatgpt] | AI tạo sinh phổ cập đến công chúng |
| 2024 | Nobel Vật lý và Hóa học [@nobel2024physics; @nobel2024chemistry] | Khoa học chính thức ghi nhận AI |
| 2018 | IDx-DR được FDA cấp phép [@abramoff2018] | AI chẩn đoán độc lập đầu tiên trong y khoa (bệnh võng mạc tiểu đường) |
| 2023 | Med-PaLM [@singhal2023medpalm] | Mô hình ngôn ngữ lớn đạt mức đỗ kỳ thi y khoa Hoa Kỳ |
| 2026 | Luật Trí tuệ nhân tạo có hiệu lực [@vn_ai_law2025] | Hành lang pháp lý cho AI tại Việt Nam |

## 1.7. AI trong y tế: trường hợp bệnh tiểu đường

Y tế là lĩnh vực gắn với AI từ thời hệ chuyên gia MYCIN [@shortliffe1976], nhưng chỉ trong khoảng mười năm gần đây AI mới đi vào thực hành lâm sàng [@topol2019]. Bệnh tiểu đường là ví dụ điển hình. Năm 2016, Gulshan và cộng sự huấn luyện mạng tích chập trên hơn 128 nghìn ảnh đáy mắt và đạt độ nhạy, độ đặc hiệu ngang bác sĩ nhãn khoa trong phát hiện bệnh võng mạc tiểu đường [@gulshan2016]. Năm 2018, hệ IDx-DR trở thành hệ AI chẩn đoán **độc lập** đầu tiên được Cục Quản lý Thực phẩm và Dược phẩm Hoa Kỳ (FDA) cấp phép, cho phép phòng khám tuyến đầu sàng lọc mà không cần bác sĩ chuyên khoa đọc ảnh [@abramoff2018]. Năm 2023, Med-PaLM cho thấy mô hình ngôn ngữ lớn có thể trả lời câu hỏi y khoa ở mức đỗ kỳ thi cấp phép hành nghề của Hoa Kỳ, đồng thời chỉ ra rủi ro ảo giác khi mô hình trả lời không có căn cứ [@singhal2023medpalm]. Rủi ro này là lý do Chương 5 kết hợp mô hình ngôn ngữ với Knowledge Graph và truy hồi tài liệu.

Nhu cầu là rất lớn. Theo Atlas Tiểu đường của Liên đoàn Đái tháo đường Quốc tế (IDF) ấn bản thứ 11, năm 2024 thế giới có khoảng 589 triệu người trưởng thành (20–79 tuổi) mắc tiểu đường, dự báo tăng lên 853 triệu vào năm 2050, và hơn bốn phần mười số người bệnh chưa được chẩn đoán [@idf2025atlas]. Ba đặc điểm của bài toán này phù hợp với các kỹ thuật của tiểu luận: (i) có dữ liệu khảo sát và xét nghiệm công khai, quy mô lớn, cập nhật hằng năm (CDC BRFSS, NHANES) cho học máy; (ii) có tri thức y khoa chuẩn hóa (tiêu chuẩn chẩn đoán của Hiệp hội Đái tháo đường Hoa Kỳ – ADA [@ada2025standards], tài liệu của NIDDK) cho Knowledge Graph và RAG; (iii) quy trình chăm sóc gồm nhiều vai trò (sàng lọc, tư vấn, theo dõi, cảnh báo) phù hợp với hệ đa agent. Đồng thời, đây là lĩnh vực đòi hỏi **thận trọng**: mô hình dự đoán chỉ hỗ trợ sàng lọc, không thay thế chẩn đoán và theo dõi của nhân viên y tế.

## 1.8. AI trong tài chính

Tài chính là một trong những lĩnh vực áp dụng tư duy định lượng sớm nhất. Năm 1952, Markowitz chứng minh nhà đầu tư nên đánh giá danh mục bằng cả lợi nhuận kỳ vọng lẫn rủi ro (phương sai) [@markowitz1952]. Năm 1968, Altman dùng phân tích phân biệt trên các chỉ số tài chính để dự báo phá sản doanh nghiệp [@altman1968]. Năm 1970, Fama tổng kết giả thuyết thị trường hiệu quả [@fama1970]: nếu giá đã phản ánh thông tin sẵn có thì việc dự báo giá bằng dữ liệu quá khứ gần như không mang lại lợi thế. Giả thuyết này là chuẩn so sánh mà các mô hình dự báo giá cổ phiếu ở Chương 4 phải vượt qua.

Mạng nơ-ron được đưa vào tài chính ngay khi chúng hồi sinh: năm 1990, Odom và Sharda dùng mạng nơ-ron dự báo phá sản và cho kết quả tốt hơn phân tích phân biệt truyền thống [@odom1990]. Giao dịch bằng thuật toán phát triển mạnh trong những năm 2000 và đi kèm rủi ro mới: ngày 06/5/2010, chỉ số Dow Jones mất gần 1.000 điểm trong vài phút rồi hồi phục trong sự kiện "Flash Crash", nơi các nhà giao dịch tần suất cao đóng vai trò khuếch đại biến động [@kirilenko2017]. Với học sâu, Krauss và cộng sự (2017) so sánh mạng nơ-ron sâu, cây tăng cường và rừng ngẫu nhiên trong chiến lược kinh doanh chênh lệch giá trên S&P 500 [@krauss2017]. Fischer và Krauss (2018) cho thấy LSTM vượt các phương pháp khác, nhưng lợi nhuận suy giảm mạnh từ khoảng năm 2010 [@fischer2018]. Nghiên cứu này là minh chứng rõ cho việc thị trường "học" và triệt tiêu các quy luật dễ khai thác. Gu, Kelly và Xiu (2020) cho thấy học máy, đặc biệt là cây hồi quy và mạng nơ-ron, đem lại lợi ích kinh tế lớn trong định giá tài sản – trong một số trường hợp tăng gấp đôi hiệu quả của các chiến lược dựa trên hồi quy truyền thống [@gu2020].

Giai đoạn gần đây đánh dấu bước chuyển sang mô hình lớn. Năm 2023, Jiang, Kelly và Xiu dạy mạng tích chập "đọc" ảnh biểu đồ giá và đạt hiệu quả vượt các tín hiệu kỹ thuật truyền thống [@jiang2023]; cùng năm, Bloomberg công bố BloombergGPT, mô hình ngôn ngữ 50 tỉ tham số chuyên cho tài chính [@wu2023bloomberggpt]. Năm 2024, TradingAgents mô phỏng cả một công ty đầu tư bằng nhiều agent mô hình ngôn ngữ lớn đóng vai nhà phân tích, nhà nghiên cứu và nhà giao dịch [@xiao2024tradingagents]. Năm 2025, Kronos – mô hình nền tảng mã nguồn mở đầu tiên cho dữ liệu nến giá (K-line), được tiền huấn luyện trên hơn 12 tỉ bản ghi nến của 45 sàn giao dịch – được chấp nhận tại hội nghị AAAI 2026 [@shi2026kronos].

Tài chính được dùng trong tiểu luận như một miền đối chứng cho y tế: dữ liệu giá cổ phiếu và giá nhà dồi dào, cập nhật liên tục, nhưng tín hiệu dự báo yếu và thay đổi theo thời gian. Bài toán giá nhà (Chương 2) và giá cổ phiếu (Chương 4) vì thế giúp làm rõ khác biệt giữa hồi quy và phân loại, giữa dữ liệu bảng và dữ liệu chuỗi, và nhấn mạnh yêu cầu đánh giá trung thực bằng baseline.

## 1.9. Các bộ dữ liệu của tiểu luận

Mỗi chương thực nghiệm dùng dữ liệu công khai, ưu tiên bản mới nhất và quy mô lớn. Bảng 1.2 liệt kê nguồn, thời điểm và vai trò của từng bộ; chi tiết làm sạch được mô tả ở chương sử dụng. Dữ liệu bảng đã làm sạch được lưu dạng CSV trong thư mục `data/processed`, kèm tệp README mô tả cột và giấy phép.

Bảng 1.2. Các bộ dữ liệu sử dụng trong tiểu luận.
| Bộ dữ liệu | Nguồn, thời điểm | Quy mô | Dùng ở |
|---|---|---|---|
| Khảo sát sức khỏe BRFSS 2025 và 2024 [@cdc_brfss2025] | CDC, Hoa Kỳ | {{v:brfss.valid}} người (2025) | Chương 1, 2, 5 |
| Khám và xét nghiệm NHANES 08/2021–08/2023 [@cdc_nhanes2023] | CDC, Hoa Kỳ | {{v:nhanes.rows}} người lớn có xét nghiệm máu | Chương 1, 2, 5, 7 |
| Dữ liệu bất động sản Hoa Kỳ | realtor.com (bản USA Real Estate, cập nhật 03/2024) [@sakib2024realtor] | {{v:ch2.house.raw_rows}} tin rao ({{v:ch2.house.n_rows}} sau làm sạch) | Chương 2 |
| Fashion-MNIST, CIFAR-10 | Zalando; Đại học Toronto | 70.000 ảnh xám; 60.000 ảnh màu | Chương 3 |
| MedMNIST v2 (RetinaMNIST, DermaMNIST) | Zenodo, 2023 | ảnh võng mạc; ảnh da | Chương 3 |
| Giá cổ phiếu hằng ngày | Yahoo Finance, đến {{v:ch4.last}} | {{v:ch4.n_tickers}} mã, {{v:ch4.n_rows}} dòng | Chương 4 |
| CGMacros, đường huyết liên tục | PhysioNet, 2025 | {{v:d4.cgm_people}} người, {{v:d4.cgm_n}} lần đo | Chương 4 |
| PM2.5 Hà Nội theo giờ | CAMS qua Open-Meteo, 08/2022–12/2026 | {{v:d4.pm_n}} giờ | Chương 4 |
| PrimeKG [@chandak2023primekg] | Harvard, 2023 | đồ thị y sinh, đồ thị con quanh 4 bệnh tiểu đường | Chương 5, 6 |
| PubMed và trích dẫn NIH iCite [@hutchins2019icite] | NLM, 2024–2026 | {{v:ch6.nodes}} bài báo, {{v:ch6.raw_cites}} cặp trích dẫn | Chương 5, 6 |
| MedQuAD [@benabacha2019medquad]; tài liệu NIDDK, CDC | NIH, 2019; truy cập 11/2026 | 345 cặp hỏi–đáp; 720 đoạn tài liệu | Chương 5 |

Hai nguyên tắc chi phối cách dùng dữ liệu. Thứ nhất, dữ liệu theo thời gian được chia theo thời gian: mô hình tiểu đường huấn luyện trên BRFSS 2025 được kiểm định thêm trên BRFSS 2024; giá cổ phiếu chia train, validation, test theo ngày; đồ thị trích dẫn kiểm định theo năm xuất bản. Thứ hai, dữ liệu liên quan tới con người (BRFSS, NHANES) là dữ liệu đã ẩn danh do cơ quan y tế công bố, chỉ dùng cho mục đích học tập.

### 1.9.1. Hai bộ dữ liệu khảo sát trong chương

Chương này khảo sát hai bộ dữ liệu y tế để minh họa bước chuyển từ luật chuyên gia sang học từ dữ liệu.

Bảng 1.3. Hai bộ dữ liệu của Chương 1.
| Bộ dữ liệu | Liên kết | Kích cỡ | Đầu ra | Phân bố đầu ra |
|---|---|---|---|---|
| CDC BRFSS 2025 | [cdc.gov/brfss](https://www.cdc.gov/brfss/) | {{v:d1.n_brfss}} người × {{v:d1.cols_brfss}} cột | đã được chẩn đoán tiểu đường hay chưa | {{v:d1.rate_brfss}} có |
| CDC NHANES 08/2021–08/2023 | [cdc.gov/nchs/nhanes](https://www.cdc.gov/nchs/nhanes/) | {{v:d1.n_nhanes}} người từ 20 tuổi có đo A1C × {{v:d1.cols_nhanes}} cột | nhóm theo A1C | bình thường {{v:d1.band_normal}}; tiền tiểu đường {{v:d1.band_pre}}; tiểu đường {{v:d1.band_diab}} |

Bảng 1.4. Bốn mẫu của BRFSS 2025.
{{t:d1.brfss}}

Bảng 1.5. Bốn mẫu của NHANES 2021–2023.
{{t:d1.nhanes}}

![Hình 1.2. Phân bố của hai bộ dữ liệu: (a) tỉ lệ đã chẩn đoán tiểu đường theo nhóm tuổi, BRFSS 2025; (b) phân bố A1C và hai ngưỡng chẩn đoán của ADA, NHANES 2021–2023.](../../../figures/tieuluan/ch1_overview/ch1_datasets.png){w=16}

**Nhận xét.** Tỉ lệ tiểu đường tăng từ {{v:d1.age_min}} ở nhóm trẻ nhất lên {{v:d1.age_max}} ở nhóm cao nhất, nên tuổi là yếu tố dự báo mạnh. BRFSS rất lớn nhưng dựa vào lời khai; NHANES nhỏ hơn nhưng có xét nghiệm máu, nhờ đó phát hiện {{v:d1.undiagnosed}} người đạt ngưỡng tiểu đường mà chưa từng được chẩn đoán. Hai bộ bổ sung cho nhau: một bộ cho quy mô, một bộ cho độ chính xác của nhãn.

### 1.9.2. Luật chuyên gia và học từ dữ liệu trên cùng một bài toán

Thí nghiệm dùng bốn yếu tố: tuổi từ 45, BMI từ 25, huyết áp cao, ít vận động. **Luật chuyên gia** báo động khi có từ ba yếu tố trở lên, không cần dữ liệu huấn luyện. **Hồi quy logistic** học trọng số của bốn yếu tố đó trên 70% dữ liệu, rồi báo động ở mức gần với số người mà luật báo động. Cả hai được chấm trên 30% còn lại.

Bảng 1.6. Luật chuyên gia và hồi quy logistic trên cùng bốn yếu tố.
{{t:d1.rules}}

Hai cách gần như ngang nhau: AUC {{v:d1.b.rule.auc}} so với {{v:d1.b.lr.auc}} trên BRFSS, {{v:d1.n.rule.auc}} so với {{v:d1.n.lr.auc}} trên NHANES. Khi chỉ có vài yếu tố đơn giản, luật do chuyên gia viết đã khai thác gần hết thông tin và dễ giải thích hơn. Lợi thế của học máy xuất hiện khi có nhiều đặc trưng: với {{v:ch2.diab.n_feat_full}} đặc trưng, mô hình tốt nhất ở Chương 2 đạt AUC {{v:ch2.diab.dep.auc}} trên BRFSS. Đây là lý do tiểu luận dùng cả hai hướng: tri thức tường minh (Chương 5) và học từ dữ liệu (Chương 2, 3, 4, 6).

## 1.10. Tiểu kết chương

Lịch sử AI để lại ba bài học cho phần còn lại của tiểu luận. Thứ nhất, các chu kỳ "hưng phấn – thất vọng" cho thấy thành công trên một bài toán hẹp không bảo đảm thành công ở mọi nơi; mọi kết quả cần được so với baseline và kiểm định trên dữ liệu mới. Thứ hai, các bước tiến lớn đều đến từ sự kết hợp của dữ liệu, sức tính toán và thuật toán; vì vậy tiểu luận ưu tiên dữ liệu công khai mới nhất, quy mô lớn. Thứ ba, các phương pháp cũ không biến mất mà trở thành nền móng: luật và tri thức tường minh của hệ chuyên gia trở lại dưới dạng Knowledge Graph, ý tưởng agent của những năm 1990 trở lại dưới dạng agent dùng mô hình ngôn ngữ lớn. Chương 2 bắt đầu từ nền móng của học máy.
