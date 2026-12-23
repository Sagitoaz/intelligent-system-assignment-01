# CHƯƠNG 2. CÁC KỸ THUẬT HỌC MÁY VÀ HỌC SÂU CƠ BẢN

## 2.1. Mở đầu và dữ liệu của chương

Chương này trình bày nền tảng của học máy (machine learning) và học sâu (deep learning): học máy là gì, một dự án dự báo đi qua những bước nào, mạng nơ-ron nhân tạo được cấu tạo và huấn luyện ra sao, đánh giá mô hình thế nào cho đúng, và đưa mô hình vào sử dụng thực tế gặp những khó khăn gì. Các khái niệm được minh họa bằng hai bài toán xuyên suốt, đại diện cho hai lĩnh vực ứng dụng của tiểu luận; bộ NHANES được thêm vào để so sánh mô hình trên dữ liệu nhỏ:

- **Tài chính – bất động sản: dự báo giá nhà.** Bộ dữ liệu USA Real Estate gồm {{v:ch2.house.raw_rows}} tin đăng thu thập từ realtor.com [@sakib2024realtor]. Phiên bản tệp đang dùng được cập nhật ngày 30/03/2024. Trường ngày bán gần nhất (`prev_sold_date`) cho thấy {{v:ch2.house.sold_2122}} số ngày bán có ghi nhận (tính từ 2015 trở đi) rơi vào 2021–2022; chỉ {{v:ch2.house.n_2023}} dòng năm 2023 và {{v:ch2.house.n_2024}} dòng năm 2024. Nói cách khác, dù tệp được cập nhật năm 2024, giá trong đó phản ánh thị trường nhà ở Hoa Kỳ giai đoạn cuối 2021 – đầu 2022. Đây là bài toán **hồi quy**.
- **Y tế: sàng lọc nguy cơ tiểu đường.** Khảo sát qua điện thoại CDC BRFSS 2025 [@cdc_brfss2025], bản mới nhất, gồm {{v:ch2.diab.n_train}} + {{v:ch2.diab.n_val}} + {{v:ch2.diab.n_test}} người trả lời hợp lệ; BRFSS 2024 ({{v:ch2.diab.n_test2024}} người) được giữ riêng để **kiểm định theo thời gian**. Nhãn là "đã từng được bác sĩ chẩn đoán tiểu đường" (không tính tiểu đường thai kỳ); chỉ khoảng {{v:ch2.diab.rate_train}} số người mang nhãn dương, nên đây là bài toán **phân loại mất cân bằng lớp**.

Mã nguồn nằm trong gói `tieuluan/ch2_ml/` (tệp `data.py` xử lý dữ liệu, `models.py` cài mạng nơ-ron bằng NumPy, PyTorch và Keras, các tệp `exp_*.py` chạy thực nghiệm, `api.py` là dịch vụ dự báo); notebook `notebooks/tieuluan/ch2_hoc_may.ipynb` tái hiện các kết quả chính.

### 2.1.1. Ba bộ dữ liệu của chương

Bảng 2.1. Ba bộ dữ liệu bảng của Chương 2.
| Bộ dữ liệu | Liên kết | Kích cỡ | Đầu ra | Phân bố đầu ra |
|---|---|---|---|---|
| CDC BRFSS 2025 | [cdc.gov/brfss](https://www.cdc.gov/brfss/) | {{v:d1.n_brfss}} người, {{v:ch2.diab.n_feat_full}} đặc trưng sau mã hóa | y = 1 nếu đã được chẩn đoán tiểu đường | {{v:d1.rate_brfss}} nhãn 1 |
| CDC NHANES 08/2021–08/2023 | [cdc.gov/nchs/nhanes](https://www.cdc.gov/nchs/nhanes/) | {{v:d2.n_nhanes}} người, 29 đặc trưng sau mã hóa | y = 1 nếu đã chẩn đoán hoặc xét nghiệm đạt ngưỡng | {{v:d2.rate_nhanes}} nhãn 1 |
| USA Real Estate (realtor.com) | [Kaggle](https://www.kaggle.com/datasets/ahmedshahriarsakib/usa-real-estate-dataset) | {{v:ch2.house.raw_rows}} tin, còn {{v:ch2.house.n_rows}} sau làm sạch | giá (USD) | trung vị {{v:ch2.house.median_price}}, lệch phải (Hình 2.3a) |

Bảng 2.2. Một số mẫu của bộ giá nhà.
{{t:d2.house}}

Bảng 2.3. Một số mẫu của NHANES (mẫu của BRFSS ở Bảng 1.4).
{{t:d2.nhanes}}

![Hình 2.1. (a) Phân bố nhãn của BRFSS 2025; (b) phân bố BMI theo nhãn của NHANES 2021–2023.](../../../figures/tieuluan/ch2_ml/ch2_datasets.png){w=16}

**Nhận xét.** Hai bộ y tế đều mất cân bằng: đoán "không" cho mọi người đã đúng hơn 80%, nên accuracy không phải thước đo phù hợp (mục 2.10). Trong NHANES, BMI trung vị là {{v:d2.bmi1}} ở nhóm tiểu đường và {{v:d2.bmi0}} ở nhóm còn lại, nhưng hai phân bố chồng lấn nhiều, nên không thể phân loại chỉ bằng BMI. Các cột A1C và đường huyết của NHANES **không** được đưa vào đầu vào vì chính chúng quyết định nhãn; dùng chúng sẽ là rò rỉ dữ liệu. Giá nhà lệch phải mạnh nên mô hình dự báo log(giá).

## 2.2. Học máy là gì và ba kiểu học

### 2.2.1. Định nghĩa

Lập trình truyền thống viết sẵn quy tắc: "nếu BMI ≥ 30 và tuổi ≥ 45 thì nguy cơ cao". Học máy đi theo chiều ngược lại: đưa cho máy nhiều **ví dụ** (dữ liệu) và để máy tự rút ra quy tắc. Theo định nghĩa kinh điển của Mitchell, một chương trình **học** từ kinh nghiệm E đối với lớp nhiệm vụ T và thước đo hiệu quả P nếu hiệu quả của nó trên T, đo bằng P, tăng lên nhờ E [@mitchell1997]. Với bài toán tiểu đường của chương: T là ước lượng khả năng một người mắc tiểu đường từ câu trả lời khảo sát; E là {{v:ch2.diab.n_train}} hồ sơ BRFSS 2025 đã biết nhãn; P là diện tích dưới đường cong ROC (AUC) trên những người chưa từng thấy.

Về mặt toán học, học có giám sát tìm một hàm f(x; θ) có tham số θ sao cho **rủi ro kỳ vọng** trên phân phối dữ liệu thật D là nhỏ nhất; vì không biết D, ta cực tiểu **rủi ro thực nghiệm** trên n mẫu huấn luyện [@hastie2009; @goodfellow2016]:

$$ \hat{\theta}=\arg\min_{\theta}\ \frac{1}{n}\sum_{i=1}^{n} L\left(y_i, f_\theta(\mathbf{x}_i)\right) + \lambda\,\Omega(\theta) $$ (2.1)

trong đó L là hàm mất mát (mục 2.7), Ω là số hạng chính quy hóa (mục 2.9). Mục tiêu thật sự không phải là khớp tốt dữ liệu đã có mà là **tổng quát hóa**: dự báo đúng trên dữ liệu mới.

### 2.2.2. Ba kiểu học

**Học có giám sát (supervised learning).** Mỗi mẫu huấn luyện là một cặp (đầu vào **x**, đáp án y). Máy học ánh xạ x → y. Nếu y là một số thực (giá nhà, tỉ suất sinh lời) thì là **hồi quy**; nếu y là một nhóm (mắc / không mắc tiểu đường) thì là **phân loại**. Cả hai thực nghiệm chính của chương đều thuộc kiểu này.

**Học không giám sát (unsupervised learning).** Chỉ có **x**, không có đáp án. Máy tìm cấu trúc ẩn: gom cụm (k-means), giảm chiều (PCA), phát hiện bất thường. Ví dụ y tế: gom bệnh nhân tiểu đường típ 2 thành các nhóm có kiểu tiến triển khác nhau (kháng insulin nặng, thiếu insulin nặng, liên quan tuổi già...) để điều trị cá thể hóa; ví dụ tài chính: phát hiện giao dịch thẻ bất thường khi chưa có nhãn gian lận.

**Học tăng cường (reinforcement learning).** Một agent quan sát trạng thái s, chọn hành động a, nhận phần thưởng r và trạng thái mới; mục tiêu là chính sách π(a|s) cực đại tổng phần thưởng chiết khấu kỳ vọng E[Σ γᵗ rₜ] [@sutton2018]. Không ai cho "đáp án đúng" cho từng bước; agent học qua thử – sai. Ví dụ tài chính: agent phân bổ danh mục được thưởng theo lợi nhuận đã điều chỉnh rủi ro; ví dụ y tế: chính sách điều chỉnh liều insulin theo đường huyết đo liên tục, phần thưởng là thời gian đường huyết nằm trong khoảng mục tiêu.

Bảng 2.4. So sánh ba kiểu học máy.
| Tiêu chí | Có giám sát | Không giám sát | Tăng cường |
|---|---|---|---|
| Dữ liệu | cặp (x, y) có nhãn | chỉ có x | chuỗi (trạng thái, hành động, phần thưởng) do tương tác sinh ra |
| Tín hiệu học | sai lệch giữa dự báo và nhãn | độ tương tự, cấu trúc của dữ liệu | phần thưởng, thường đến muộn |
| Đầu ra | hàm dự báo f(x) | cụm, biểu diễn thu gọn, điểm bất thường | chính sách hành động π |
| Ví dụ y tế | dự báo tiểu đường từ BRFSS (chương này) | gom nhóm kiểu hình bệnh nhân típ 2 | điều chỉnh liều insulin |
| Ví dụ tài chính | dự báo giá nhà (chương này), chấm điểm tín dụng | phân khúc khách hàng, phát hiện giao dịch lạ | agent giao dịch, phân bổ danh mục |
| Thuật toán tiêu biểu | hồi quy tuyến tính/logistic, cây tăng cường, MLP | k-means, PCA, autoencoder | Q-learning, policy gradient |

Giữa các kiểu học còn có **học bán giám sát** (ít nhãn, nhiều dữ liệu không nhãn) và **học tự giám sát** (tự tạo nhãn từ chính dữ liệu, ví dụ che một từ rồi đoán lại), là nền tảng của các mô hình ngôn ngữ lớn dùng ở Chương 5.

:::question 1
Explain the concept of Machine Learning. Distinguish supervised learning, unsupervised learning, and reinforcement learning. Give a practical example of each approach. (Giải thích khái niệm học máy; phân biệt học có giám sát, không giám sát và tăng cường; cho ví dụ thực tế mỗi loại.)
:::

:::answer
**Khái niệm.** Học máy là cách xây dựng chương trình tự rút ra quy luật từ dữ liệu thay vì được lập trình sẵn quy tắc. Theo Mitchell, chương trình học từ kinh nghiệm E đối với nhiệm vụ T và thước đo P nếu hiệu quả trên T, đo bằng P, tăng nhờ E. Về toán học, học có giám sát tìm tham số θ cực tiểu mất mát trung bình trên dữ liệu huấn luyện (công thức 2.1), nhưng mục tiêu cuối cùng là dự báo tốt trên dữ liệu mới (tổng quát hóa).

**Ba kiểu học (Bảng 2.4):**

- **Có giám sát:** dữ liệu có nhãn (x, y); học ánh xạ x → y. Nhãn là số → hồi quy; nhãn là nhóm → phân loại. *Ví dụ:* dự báo một người có mắc tiểu đường từ {{v:ch2.diab.n_feat_full}} đặc trưng khảo sát BRFSS 2025 (AUC {{v:ch2.diab.dep.auc}}, mục 2.10); dự báo giá nhà Hoa Kỳ từ {{v:ch2.house.n_rows}} tin đăng (R² trên log giá {{v:ch2.house.hgb.r2}}, mục 2.4).
- **Không giám sát:** chỉ có x; máy tự tìm cấu trúc (gom cụm, giảm chiều, bất thường). *Ví dụ:* gom bệnh nhân tiểu đường típ 2 thành các phân nhóm có diễn tiến khác nhau; phân khúc khách hàng ngân hàng; phát hiện giao dịch thẻ bất thường khi chưa có nhãn gian lận.
- **Tăng cường:** agent tương tác với môi trường, chọn hành động, nhận phần thưởng và học chính sách cực đại tổng phần thưởng dài hạn; không có đáp án cho từng bước. *Ví dụ:* agent phân bổ danh mục đầu tư được thưởng theo lợi nhuận điều chỉnh rủi ro; chính sách điều chỉnh liều insulin theo đường huyết đo liên tục.

**Khác biệt cốt lõi** nằm ở tín hiệu học: có giám sát học từ sai lệch so với nhãn; không giám sát học từ cấu trúc của chính dữ liệu; tăng cường học từ phần thưởng, thường đến muộn và phụ thuộc chuỗi hành động.
:::

## 2.3. Quy trình phát triển một mô hình dự báo

Một mô hình học máy hữu ích là kết quả của cả một quy trình, trong đó bước "chọn thuật toán" chỉ chiếm phần nhỏ. Hình 2.2 tóm tắt tám bước và hai vòng lặp quay lại; các tiểu mục dưới đây mô tả từng bước bằng chính hai bài toán của chương.

![Hình 2.2. Quy trình phát triển mô hình dự báo: tám bước tuần tự, vòng lặp cải tiến khi đánh giá trên validation chưa đạt và vòng lặp huấn luyện lại khi giám sát sau triển khai phát hiện dữ liệu trôi.](../../../figures/tieuluan/ch2_ml/ch2_workflow.png){w=16}

### 2.3.1. Xác định bài toán và thu thập dữ liệu

Bước đầu tiên là trả lời: dự báo **cái gì**, **cho ai**, dùng **để làm gì**, và đo thành công bằng **thước đo nào**. Với tiểu đường, đầu ra là xác suất đã được chẩn đoán; mục đích là sàng lọc, nên bỏ sót người bệnh (âm tính giả) tốn kém hơn báo động nhầm, và thước đo chính là AUC, PR-AUC, recall chứ không phải accuracy (mục 2.10). Với giá nhà, đầu ra là giá (USD); thước đo gồm sai số tuyệt đối trung bình (MAE, tính bằng USD, dễ hiểu với người mua bán) và sai số phần trăm (MAPE, so sánh được giữa nhà rẻ và nhà đắt).

Dữ liệu cần **đủ nhiều, đại diện và đúng thời điểm sử dụng**. BRFSS được chọn vì là khảo sát quốc gia, lặp hằng năm, bản 2025 là mới nhất; bản 2024 cho phép kiểm tra mô hình có còn đúng với một năm khác hay không. Bộ giá nhà có hơn hai triệu tin, phủ {{v:ch2.house.n_states}} bang và vùng lãnh thổ, {{v:ch2.house.n_zip}} mã bưu chính.

### 2.3.2. Làm sạch và tiền xử lý

Dữ liệu thực tế luôn có lỗi. Bảng 2.5 ghi lại từng bước làm sạch bộ giá nhà (hàm `clean_house`): bỏ dòng thiếu giá hoặc vị trí; chỉ giữ nhà ở có đủ số phòng ngủ, phòng tắm, diện tích (bỏ tin rao bán đất trống, vốn là một thị trường khác); bỏ tin trùng lặp; bỏ giá trị ngoại lai như nhà giá 0 USD hay giá trên 2 tỉ USD (lỗi nhập liệu), diện tích sàn ngoài 300–15.000 foot vuông, giá mỗi foot vuông ngoài 10–5.000 USD.

Bảng 2.5. Các bước làm sạch dữ liệu giá nhà.
{{t:ch2.house_cleaning}}

**Tiền xử lý** biến dữ liệu thô thành ma trận số cho mô hình. Với BRFSS (hàm `diabetes_preprocessor`): cột số (nhóm tuổi, BMI, tự đánh giá sức khỏe, số ngày sức khỏe kém) được điền giá trị thiếu bằng trung vị, thêm cột cờ "có thiếu hay không", rồi **chuẩn hóa** z = (x − μ)/σ để các cột cùng thang đo; cột phân loại (giới tính, hút thuốc, thu nhập, học vấn, các câu có/không) coi "thiếu" là một nhóm riêng rồi mã hóa **one-hot**. Thu nhập bị thiếu ở khoảng 15% người trả lời; bỏ những người này sẽ làm lệch mẫu, còn giữ nhóm "không trả lời" cho phép mô hình tự học xem việc không trả lời có mang thông tin hay không. Kết quả là {{v:ch2.diab.n_feat_full}} đặc trưng số. Mọi tham số tiền xử lý (trung vị, μ, σ, danh sách nhóm) chỉ được **tính trên tập train** rồi áp nguyên cho validation và test; tính trên toàn bộ dữ liệu là một dạng rò rỉ thông tin.

### 2.3.3. Xây dựng đặc trưng (feature engineering)

Đặc trưng tốt thường quan trọng hơn mô hình phức tạp. Ba kỹ thuật được dùng cho giá nhà (lớp `HouseFeatures`):

- **Biến đổi log.** Giá và diện tích lệch phải mạnh (Hình 2.3a). Mô hình dự báo **log(giá)**: sai số trên log tương ứng sai số **tương đối**, nên căn 100 nghìn và căn 2 triệu USD được đối xử công bằng; dự báo được đổi về USD bằng hàm mũ.
- **Mã hóa mục tiêu (target encoding)** cho biến có quá nhiều giá trị: {{v:ch2.house.n_zip}} mã bưu chính và {{v:ch2.house.n_cities}} thành phố không thể one-hot. Thay mỗi mã bằng mức giá điển hình của khu vực, "co" về trung bình của bang khi khu vực có ít căn [@micci2001]:

$$ \mathrm{TE}(z)=\frac{n_z\,\bar{y}_z + m\,\bar{y}_{\mathrm{bang}}}{n_z+m},\qquad m=20 $$ (2.2)

với n(z) là số căn và ȳ(z) là trung bình log(giá) của khu vực z. Áp tương tự cho log(giá/foot vuông). Nếu tính TE trên chính các căn đang huấn luyện, mô hình "nhìn thấy" nhãn của mình; vì vậy TE của tập train được tính **chéo 5 phần** (out-of-fold): mỗi phần được mã hóa bằng thống kê của bốn phần còn lại.
- **Đặc trưng chỉ báo**: có hay không có thông tin diện tích lô đất, tin đã bán hay đang rao.

![Hình 2.3. (a) Phân bố giá của {{v:ch2.house.n_rows}} căn sau làm sạch, trung vị {{v:ch2.house.median_price}}; (b) giá bán trung vị theo tháng của các căn đã bán, tăng {{v:ch2.house.m_growth}} từ 10/2021 đến 04/2022.](../../../figures/tieuluan/ch2_ml/ch2_house_data.png){w=16}

### 2.3.4. Chia dữ liệu: train, validation, test

Dữ liệu được chia thành ba phần với ba vai trò tách bạch: **train** để mô hình học tham số; **validation** để người làm chọn mô hình, siêu tham số, ngưỡng quyết định, thời điểm dừng; **test** chỉ dùng **một lần** ở cuối để ước lượng hiệu quả trên dữ liệu mới. Nếu chọn mô hình dựa trên test, test không còn "mới" và kết quả bị lạc quan.

Cách chia phải mô phỏng đúng tình huống sử dụng:

- **Giá nhà, chia theo căn nhà.** Cùng một căn có thể xuất hiện hai lần (một tin "đã bán", một tin "đang rao"). Chia ngẫu nhiên từng dòng sẽ để căn đó vừa ở train vừa ở test, mô hình chỉ cần "nhớ" là đoán đúng. Hàm `split_by_property` chia 80/10/10 theo **mã căn nhà** (GroupShuffleSplit): {{v:ch2.house.train}} / {{v:ch2.house.val}} / {{v:ch2.house.test}} dòng.
- **Giá nhà, chia theo thời gian.** Mô hình định giá được dùng cho giao dịch **tương lai**. Hàm `split_by_time` lấy riêng các căn đã bán: học trên giao dịch 10/2021–01/2022 ({{v:ch2.house.t.train}}), chọn mô hình trên 02/2022 ({{v:ch2.house.t.val}}), kiểm tra trên 03–05/2022 ({{v:ch2.house.t.test}}).
- **Tiểu đường.** BRFSS 2025 chia 70/15/15 có **phân tầng** (giữ nguyên tỉ lệ lớp ở cả ba phần); BRFSS 2024 là tập kiểm định theo thời gian, hoàn toàn độc lập.

### 2.3.5. Huấn luyện, kiểm định và kiểm tra

Huấn luyện là giải bài toán tối ưu (2.1) trên tập train, thường bằng gradient descent (mục 2.8). Ở bước kiểm định, nhiều mô hình được so trên validation, luôn kèm một **baseline** đơn giản (đoán trung vị, đoán "không") để biết mô hình có thực sự học được gì. Cuối cùng mô hình được chọn chấm **một lần** trên test; kết quả này là con số báo cáo. Nếu chưa đạt, quay lại sửa đặc trưng hoặc mô hình (vòng lặp cam trên Hình 2.2); sau khi triển khai, giám sát dữ liệu mới và huấn luyện lại khi cần (vòng lặp xanh, mục 2.11).

:::question 2
Describe the complete workflow for developing a Machine Learning prediction model. Explain data collection, preprocessing, feature engineering, model training, validation, and testing. (Mô tả quy trình đầy đủ phát triển mô hình dự báo: thu thập, tiền xử lý, đặc trưng, huấn luyện, kiểm định, kiểm tra.)
:::

:::answer
Quy trình gồm tám bước có vòng lặp (Hình 2.2):

1. **Xác định bài toán:** đầu ra, mục đích, thước đo. Sàng lọc tiểu đường ưu tiên recall và PR-AUC vì bỏ sót người bệnh tốn kém; giá nhà dùng MAE (USD) và MAPE.
2. **Thu thập dữ liệu** đủ lớn, đại diện, đúng thời điểm: BRFSS 2025 ({{v:ch2.diab.n_train}} người để học) và BRFSS 2024 để kiểm định thời gian; {{v:ch2.house.raw_rows}} tin đăng nhà realtor.com.
3. **Làm sạch, tiền xử lý:** bỏ trùng lặp, ngoại lai, dòng thiếu thông tin cốt lõi (từ {{v:ch2.house.raw_rows}} còn {{v:ch2.house.n_rows}} căn, Bảng 2.5); điền giá trị thiếu (trung vị + cờ thiếu), chuẩn hóa z-score, one-hot biến phân loại. Mọi tham số tiền xử lý chỉ tính trên train.
4. **Xây dựng đặc trưng:** biến đổi log cho giá và diện tích; mã hóa mục tiêu cho {{v:ch2.house.n_zip}} mã bưu chính (công thức 2.2, tính chéo 5 phần để không rò rỉ nhãn). Riêng đặc trưng này đưa R² trên log giá từ 0 (đoán trung vị) lên {{v:ch2.house.zip.r2}}.
5. **Huấn luyện** trên train: tìm tham số cực tiểu mất mát (2.1), thường bằng gradient descent.
6. **Kiểm định (validation):** so nhiều mô hình với baseline, chọn siêu tham số, ngưỡng quyết định, điểm dừng sớm.
7. **Kiểm tra (test):** chấm một lần duy nhất mô hình đã chọn; đây là con số báo cáo.
8. **Triển khai và giám sát:** đóng gói mô hình cùng bộ tiền xử lý thành API, theo dõi dữ liệu trôi, huấn luyện lại.

**Chia dữ liệu phải mô phỏng cách dùng thật:** giá nhà chia theo căn nhà (một căn không được nằm ở cả train lẫn test) và thêm một phép chia theo thời gian (học 10/2021–01/2022, kiểm tra 03–05/2022); tiểu đường chia phân tầng 70/15/15 trên 2025 và kiểm tra thêm trên toàn bộ 2024. Sai lầm phổ biến nhất của cả quy trình là **rò rỉ dữ liệu**: chuẩn hóa hay mã hóa trên toàn bộ dữ liệu, trộn ngẫu nhiên dữ liệu thời gian, hoặc chọn mô hình dựa trên test.
:::

## 2.4. Phân loại và hồi quy

### 2.4.1. Khác biệt cơ bản

Cả hai đều là học có giám sát; khác nhau ở **kiểu của nhãn** y, kéo theo khác nhau ở lớp ra của mô hình, hàm mất mát và thước đo (Bảng 2.6).

Bảng 2.6. So sánh phân loại và hồi quy.
| Tiêu chí | Phân loại (classification) | Hồi quy (regression) |
|---|---|---|
| Nhãn y | một nhóm rời rạc: {0, 1} hoặc {1, ..., K} | một số thực |
| Đầu ra mô hình | xác suất từng lớp (sigmoid, softmax), rồi áp ngưỡng | giá trị số (lớp ra tuyến tính) |
| Hàm mất mát điển hình | entropy chéo nhị phân / nhiều lớp | MSE, MAE, Huber |
| Thước đo | accuracy, precision, recall, F1, AUC, PR-AUC | RMSE, MAE, MAPE, R² |
| Quyết định cuối | cần chọn ngưỡng theo chi phí sai lầm | thường dùng trực tiếp, kèm khoảng tin cậy |

### 2.4.2. Ba ví dụ: tiểu đường, giá cổ phiếu, giá nhà

**Dự báo tiểu đường** là phân loại: nhãn là "mắc" hay "không mắc". Mô hình xuất xác suất p, rồi bác sĩ hoặc hệ thống chọn ngưỡng để quyết định ai cần xét nghiệm A1C. Nếu muốn phân biệt thêm "tiền tiểu đường" thì thành phân loại ba lớp (mục 2.7.3). Nếu đích là **chỉ số HbA1c** (ví dụ 6,8%) thì bài toán lại thành hồi quy; cùng một lĩnh vực có thể đặt bài toán theo cả hai cách.

**Dự báo giá cổ phiếu** có thể đặt theo cả hai cách. Hồi quy: dự báo tỉ suất sinh lời ngày mai r = (giá ngày mai − giá hôm nay) / giá hôm nay, đánh giá bằng RMSE. Phân loại: dự báo **chiều** tăng hay giảm, đánh giá bằng accuracy hoặc AUC, vì với nhà đầu tư đoán đúng chiều thường quan trọng hơn đoán đúng độ lớn [@krauss2017; @gu2020]. Chuỗi giá có tính thời gian và nhiễu cao; phần mô hình chuỗi (RNN, LSTM) được trình bày ở Chương 4.

**Dự báo giá nhà** là hồi quy điển hình: đầu ra là một số tiền. Muốn biến thành phân loại có thể chia khoảng giá (rẻ / trung bình / đắt) hoặc hỏi "căn này có bị rao cao hơn giá thị trường 10% không", nhưng sẽ mất thông tin độ lớn.

### 2.4.3. Thực nghiệm hồi quy giá nhà

Sáu mô hình được so sánh trên cùng bộ đặc trưng (Bảng 2.7): (1) baseline đoán trung vị toàn quốc; (2) trung bình log(giá) theo mã bưu chính, tức chỉ dùng vị trí; (3) hồi quy tuyến tính có phạt L2 nhẹ (Ridge); (4) rừng ngẫu nhiên [@breiman2001] trên mẫu con 200 nghìn căn để vừa thời gian CPU; (5) HistGradientBoosting, cây tăng cường gradient [@friedman2001] trên biểu đồ tần suất (histogram) theo ý tưởng của LightGBM [@ke2017lightgbm], học trên toàn bộ {{v:ch2.house.train}} căn train; (6) MLP hai lớp ẩn (128, 64) bằng PyTorch, mất mát MSE trên log(giá) đã chuẩn hóa, Adam, dừng sớm theo validation. Bốn thước đo trên tập test (đơn vị USD sau khi đổi log về giá):

$$ \mathrm{RMSE}=\sqrt{\frac{1}{n}\sum_i (y_i-\hat{y}_i)^2},\quad \mathrm{MAE}=\frac{1}{n}\sum_i |y_i-\hat{y}_i|,\quad \mathrm{MAPE}=\frac{1}{n}\sum_i \frac{|y_i-\hat{y}_i|}{y_i},\quad R^2=1-\frac{\sum_i (y_i-\hat{y}_i)^2}{\sum_i (y_i-\bar{y})^2} $$ (2.3)

Bảng 2.7. Hồi quy giá nhà trên tập test ({{v:ch2.house.test}} căn, chia theo căn nhà).
{{t:ch2.house_models}}

Kết quả cho thấy ba điều. Thứ nhất, **đặc trưng vị trí** quyết định phần lớn: chỉ riêng mức giá điển hình của mã bưu chính đã đưa R² (log) từ 0 lên {{v:ch2.house.zip.r2}}. Thứ hai, thêm diện tích, số phòng và để mô hình tuyến tính kết hợp các đặc trưng nâng R² lên {{v:ch2.house.lin.r2}}, MAPE còn {{v:ch2.house.lin.mape}}. Thứ ba, mô hình cây nắm được **tương tác phi tuyến** (một foot vuông ở California đắt hơn nhiều so với ở Ohio): HistGradientBoosting tốt nhất với MAE {{v:ch2.house.hgb.mae}}, MAPE {{v:ch2.house.hgb.mape}}, R² (log) {{v:ch2.house.hgb.r2}}; {{v:ch2.house.within_20}} số căn được dự báo sai không quá 20%. MLP đứng sát sau (MAPE {{v:ch2.house.mlp.mape}}) nhưng tốn thời gian huấn luyện hơn; kết quả này phù hợp với nhận định rằng trên dữ liệu bảng, cây tăng cường vẫn thường mạnh hơn hoặc ngang mạng nơ-ron [@grinsztajn2022; @shwartzziv2022]. RMSE tính bằng USD lớn hơn nhiều so với MAE vì bị chi phối bởi các căn hàng triệu USD; đây là lý do báo cáo cả MAE và MAPE.

![Hình 2.4. Giá dự báo so với giá thực tế của HistGradientBoosting trên tập test (thang log); ô càng đậm càng nhiều căn. Các điểm bám quanh đường chéo; sai số tương đối lớn hơn ở phân khúc rẻ.](../../../figures/tieuluan/ch2_ml/ch2_house_scatter.png){w=10}

**Kiểm định theo thời gian.** Bảng 2.8 là phép chia thứ hai: học trên giao dịch 10/2021–01/2022, kiểm tra trên 03–05/2022.

Bảng 2.8. Hồi quy giá nhà, kiểm định theo thời gian (học 10/2021–01/2022, kiểm tra {{v:ch2.house.t.test}} giao dịch 03–05/2022).
{{t:ch2.house_temporal}}

MAPE của HistGradientBoosting ({{v:ch2.house.t.hgb.mape}}) vẫn tốt, nhưng cột cuối lộ ra một vấn đề mà phép chia ngẫu nhiên không thấy: tỉ số trung vị giữa giá dự báo và giá thật là {{v:ch2.house.t.hgb.ratio}}, tức mô hình **định giá thấp có hệ thống** khoảng {{v:ch2.house.t.hgb.under}}. Nguyên nhân là thị trường tăng nhanh trong giai đoạn này (Hình 2.3b: giá trung vị từ {{v:ch2.house.m_first}} lên {{v:ch2.house.m_last}}); mô hình học giá của quá khứ nên luôn "chậm" một nhịp, và tỉ số giảm dần từ {{v:ch2.house.t.first_ratio}} ({{v:ch2.house.t.first_month}}) xuống {{v:ch2.house.t.last_ratio}} ({{v:ch2.house.t.last_month}}). Đây là ví dụ cụ thể của **trôi dữ liệu** (data drift) trong tài chính, sẽ bàn ở mục 2.11.

:::question 3
What is the difference between classification and regression? Explain their differences using diabetes prediction, stock prediction, and house price prediction. (Khác biệt giữa phân loại và hồi quy, giải thích qua dự báo tiểu đường, cổ phiếu, giá nhà.)
:::

:::answer
**Khác biệt cơ bản.** Cả hai là học có giám sát. **Phân loại** dự báo một nhóm rời rạc (mắc / không mắc); mô hình xuất xác suất qua sigmoid hoặc softmax, học bằng entropy chéo, đánh giá bằng accuracy, precision, recall, F1, AUC, và cần chọn ngưỡng để ra quyết định. **Hồi quy** dự báo một số thực; lớp ra tuyến tính, học bằng MSE (hoặc MAE, Huber), đánh giá bằng RMSE, MAE, MAPE, R² (Bảng 2.6).

**Ba ví dụ:**

- **Tiểu đường – phân loại.** Nhãn "đã được chẩn đoán tiểu đường" (có/không). Mô hình của chương cho xác suất, AUC {{v:ch2.diab.dep.auc}} trên BRFSS 2025; ngưỡng được chọn trên validation. Có thể mở rộng thành ba lớp (không / tiền tiểu đường / tiểu đường). Nếu đích là chỉ số HbA1c thì lại là hồi quy.
- **Cổ phiếu – cả hai cách.** Hồi quy: dự báo tỉ suất sinh lời ngày mai, đo bằng RMSE. Phân loại: dự báo chiều tăng/giảm, đo bằng accuracy hoặc AUC; trong giao dịch, đúng chiều thường quan trọng hơn đúng độ lớn. Dữ liệu là chuỗi thời gian nên phải chia theo thời gian (Chương 4).
- **Giá nhà – hồi quy.** Đầu ra là số tiền. Trên {{v:ch2.house.test}} căn test, HistGradientBoosting đạt MAE {{v:ch2.house.hgb.mae}}, MAPE {{v:ch2.house.hgb.mape}}, R² (log giá) {{v:ch2.house.hgb.r2}}, so với baseline đoán trung vị có MAPE {{v:ch2.house.base.mape}} (Bảng 2.7). Có thể chuyển thành phân loại theo khoảng giá nhưng mất thông tin độ lớn.

**Điểm cần lưu ý:** cùng một lĩnh vực có thể đặt bài toán theo cả hai cách; lựa chọn phụ thuộc vào quyết định mà người dùng cần đưa ra (cần một con số hay cần một nhãn hành động).
:::

## 2.5. Kiến trúc mạng nơ-ron nhân tạo

### 2.5.1. Nơ-ron nhân tạo

Một nơ-ron nhân tạo nhận vector đầu vào **x** = (x₁, ..., x_d), nhân mỗi thành phần với một **trọng số** w_j, cộng thêm **độ lệch** (bias) b, rồi đưa qua **hàm kích hoạt** φ:

$$ z=\sum_{j=1}^{d} w_j x_j + b=\mathbf{w}^{\top}\mathbf{x}+b,\qquad a=\varphi(z) $$ (2.4)

Trọng số cho biết mỗi đầu vào ảnh hưởng mạnh hay yếu, cùng chiều hay ngược chiều tới nơ-ron; bias dịch chuyển ngưỡng kích hoạt, cho phép nơ-ron "bật" ngay cả khi mọi đầu vào bằng 0 (về hình học: siêu phẳng wᵀx + b = 0 không bị buộc phải đi qua gốc tọa độ). Hàm kích hoạt đưa vào tính **phi tuyến**; nếu bỏ đi, nhiều lớp chồng lên nhau vẫn chỉ tương đương một phép biến đổi tuyến tính. Các hàm thường dùng: ReLU(z) = max(0, z) cho lớp ẩn [@nair2010], sigmoid σ(z) = 1/(1 + e⁻ᶻ) cho xác suất nhị phân, softmax cho xác suất nhiều lớp, và hàm đồng nhất cho hồi quy.

### 2.5.2. Mạng nhiều lớp (MLP)

Mạng nơ-ron truyền thẳng nhiều lớp (multilayer perceptron, MLP) xếp các nơ-ron thành lớp; mỗi nơ-ron của lớp này nối tới mọi nơ-ron của lớp sau (Hình 2.5):

- **Lớp vào (input layer)** không tính toán, chỉ nhận vector đặc trưng; số nút bằng số đặc trưng ({{v:ch2.diab.n_feat_full}} với BRFSS).
- **Các lớp ẩn (hidden layers)** biến đổi dần dữ liệu thành các biểu diễn ngày càng hữu ích cho nhiệm vụ. Mỗi lớp ẩn l có ma trận trọng số Wˡ và vector bias bˡ. Định lý xấp xỉ vạn năng cho biết một lớp ẩn đủ rộng có thể xấp xỉ mọi hàm liên tục trên miền đóng, bị chặn [@hornik1989]; trên thực tế mạng sâu hơn thường học hiệu quả hơn mạng rộng một lớp [@lecun2015].
- **Lớp ra (output layer)** có số nơ-ron và hàm kích hoạt theo loại bài toán: 1 nơ-ron sigmoid cho phân loại nhị phân, K nơ-ron softmax cho K lớp, 1 nơ-ron tuyến tính cho hồi quy.

![Hình 2.5. MLP dùng cho bài toán tiểu đường: {{v:ch2.diab.n_feat_full}} đặc trưng vào, năm lớp ẩn ReLU (64, 64, 32, 32, 16 nơ-ron), một nơ-ron sigmoid ra xác suất; mỗi đường nối là một trọng số, mỗi nơ-ron (trừ lớp vào) có một bias.](../../../figures/tieuluan/ch2_ml/ch2_ann.png){w=15}

Một lớp nối m nơ-ron tới k nơ-ron có m·k trọng số và k bias. Mạng trên Hình 2.5 có {{v:deep.brfss.params}} tham số. Tất cả đều được **học** từ dữ liệu; còn số lớp, số nơ-ron, hàm kích hoạt là **siêu tham số** do người thiết kế chọn trên validation. Trọng số được khởi tạo ngẫu nhiên (không được khởi tạo bằng 0, nếu không mọi nơ-ron trong lớp sẽ học giống hệt nhau); với ReLU, khởi tạo He lấy W ~ N(0, 2/m) với m là số nơ-ron vào để phương sai tín hiệu không tắt dần hay bùng nổ qua các lớp [@he2015init].

:::question 4
Explain the architecture of an Artificial Neural Network. What are the roles of input layers, hidden layers, output layers, weights, and biases? (Kiến trúc mạng nơ-ron nhân tạo; vai trò của lớp vào, lớp ẩn, lớp ra, trọng số và bias.)
:::

:::answer
**Kiến trúc.** Mạng nơ-ron nhân tạo gồm các nơ-ron xếp thành lớp. Mỗi nơ-ron tính z = wᵀx + b rồi a = φ(z) (công thức 2.4). Trong MLP, mỗi nơ-ron nối tới mọi nơ-ron của lớp kế tiếp; tín hiệu đi một chiều từ vào tới ra.

**Vai trò từng thành phần:**

- **Lớp vào:** nhận vector đặc trưng, không tính toán; số nút bằng số đặc trưng.
- **Lớp ẩn:** biến đổi phi tuyến liên tiếp (thường dùng ReLU), học ra các biểu diễn trung gian, ví dụ tổ hợp "BMI cao và có huyết áp cao và tuổi trên 55". Càng nhiều lớp và nơ-ron, mạng càng biểu diễn được hàm phức tạp nhưng càng dễ quá khớp.
- **Lớp ra:** cho kết quả theo loại bài toán: 1 nơ-ron sigmoid (xác suất nhị phân), K nơ-ron softmax (K lớp), 1 nơ-ron tuyến tính (hồi quy).
- **Trọng số W:** độ mạnh và chiều ảnh hưởng của mỗi kết nối; là phần chính mà mạng học được.
- **Bias b:** dịch ngưỡng kích hoạt, cho phép siêu phẳng quyết định không phải đi qua gốc tọa độ.
- **Hàm kích hoạt:** tạo tính phi tuyến; thiếu nó, nhiều lớp chỉ tương đương một lớp tuyến tính.

**Ví dụ của chương (Hình 2.5):** MLP {{v:deep2.arch}} cho BRFSS có {{v:ch2.diab.n_feat_full}} đặc trưng vào, năm lớp ẩn ReLU và một nơ-ron sigmoid ra xác suất tiểu đường, tức sáu lớp có tham số. Số tham số: {{v:deep2.layer_sum}} = {{v:deep.brfss.params}}, tất cả được học bằng lan truyền ngược (mục 2.6). Trọng số khởi tạo ngẫu nhiên theo He, bias bằng 0. Toàn mạng là hợp của các hàm đơn giản (mục 2.6.4).
:::

## 2.6. Lan truyền tiến và lan truyền ngược

### 2.6.1. Lan truyền tiến

Với mạng L lớp, ký hiệu A⁰ = **x** là đầu vào. Lan truyền tiến (forward propagation) tính lần lượt từ lớp 1 tới lớp L (viết cho một lô gồm n mẫu, mỗi hàng là một mẫu):

$$ \mathbf{Z}^{l}=\mathbf{A}^{l-1}\mathbf{W}^{l}+\mathbf{b}^{l},\qquad \mathbf{A}^{l}=\varphi^{l}(\mathbf{Z}^{l}),\qquad l=1,\dots,L $$ (2.5)

Đầu ra Aᴸ là dự báo ŷ (với bài tiểu đường là xác suất p = σ(Zᴸ)); so với nhãn y bằng hàm mất mát L(y, ŷ). Các giá trị Zˡ, Aˡ được **lưu lại** vì lan truyền ngược cần dùng.

### 2.6.2. Lan truyền ngược và quy tắc chuỗi

Huấn luyện cần gradient ∂L/∂Wˡ, ∂L/∂bˡ của mất mát theo **mọi** tham số. Lan truyền ngược (backpropagation) [@rumelhart1986] tính tất cả trong một lượt đi ngược từ lớp ra, dựa trên **quy tắc chuỗi**: nếu L phụ thuộc Wˡ qua Zˡ thì ∂L/∂Wˡ = (∂L/∂Zˡ)·(∂Zˡ/∂Wˡ). Đặt **δˡ = ∂L/∂Zˡ** (sai số tại lớp l), ta có bốn phương trình:

$$ \boldsymbol{\delta}^{L}=\frac{\partial L}{\partial \mathbf{A}^{L}}\odot\varphi^{L\prime}(\mathbf{Z}^{L}) $$ (2.6)

$$ \boldsymbol{\delta}^{l-1}=\left(\boldsymbol{\delta}^{l}\,(\mathbf{W}^{l})^{\top}\right)\odot\varphi^{l-1\,\prime}(\mathbf{Z}^{l-1}) $$ (2.7)

$$ \frac{\partial L}{\partial \mathbf{W}^{l}}=(\mathbf{A}^{l-1})^{\top}\boldsymbol{\delta}^{l},\qquad \frac{\partial L}{\partial \mathbf{b}^{l}}=\sum_{i=1}^{n}\boldsymbol{\delta}^{l}_{i} $$ (2.8)

trong đó ⊙ là nhân từng phần tử; với ReLU, φ′(z) = 1 nếu z > 0 và 0 nếu ngược lại. Một trường hợp đặc biệt quan trọng: lớp ra sigmoid đi với entropy chéo nhị phân (BCE) cho δᴸ rất gọn, vì đạo hàm của −ln σ triệt tiêu với đạo hàm của σ:

$$ \frac{\partial L}{\partial p}=\frac{p-y}{p(1-p)},\quad \frac{\partial p}{\partial z}=p(1-p)\ \Rightarrow\ \delta^{L}=\frac{\partial L}{\partial z}=p-y $$ (2.9)

(chia thêm cho n khi mất mát là trung bình trên lô). Softmax đi với entropy chéo nhiều lớp cũng cho δᴸ = p − onehot(y). Có gradient rồi, mỗi tham số được cập nhật ngược hướng gradient: θ ← θ − η·∂L/∂θ (mục 2.8).

**Ví dụ tính tay.** Một nơ-ron sigmoid, một đầu vào x = 2, w = 0,5, b = −0,5, nhãn y = 1. Tiến: z = 0,5·2 − 0,5 = 0,5; p = σ(0,5) ≈ 0,622; L = −ln 0,622 ≈ 0,474. Ngược: δ = p − y = −0,378; ∂L/∂w = δ·x = −0,756; ∂L/∂b = δ = −0,378. Với η = 0,1: w ← 0,5 + 0,0756 = 0,5756; b ← −0,5 + 0,0378 = −0,4622. Tiến lại: z = 0,689, p ≈ 0,666, L ≈ 0,407: mất mát đã giảm.

### 2.6.3. Kiểm tra gradient

Bản NumPy (lớp `NumpyMLP` trong `models.py`) cài đúng các công thức (2.5)–(2.9) và thuật toán Adam [@kingma2015adam] bằng tay. Để chắc chắn lan truyền ngược đúng, gradient giải tích được so với **gradient số** tính bằng sai phân trung tâm, (L(θ + h) − L(θ − h))/(2h) với h = 10⁻⁵, trên một mạng nhỏ 6–5–4–1 dùng số thực 64 bit. Trên toàn bộ {{v:ch2.gc.n}} tham số, sai số tương đối lớn nhất là {{v:ch2.gc.max}} (trung bình {{v:ch2.gc.mean}}), tức gradient giải tích và gradient số trùng nhau tới năm, sáu chữ số; một lỗi cài đặt thật (sai dấu, thiếu thừa số, nhầm chiều ma trận) cho sai số cỡ 10⁻¹ trở lên. Khi khởi tạo mọi bias bằng 0, một số nơ-ron có z đúng bằng 0, điểm gãy của ReLU nơi đạo hàm không tồn tại, nên phép kiểm tra khởi tạo bias ngẫu nhiên nhỏ.

### 2.6.4. Mạng sáu lớp là hợp của các hàm

Một mạng nơ-ron là **hợp của nhiều hàm đơn giản**: đầu ra của hàm này là đầu vào của hàm sau. Mạng {{v:deep2.arch}} dùng cho BRFSS có sáu lớp có tham số:

$$ f(\mathbf{x})=\left(\sigma\circ L_6\circ R\circ L_5\circ R\circ L_4\circ R\circ L_3\circ R\circ L_2\circ R\circ L_1\right)(\mathbf{x}) $$

Đọc từ phải sang trái: x đi qua L₁, rồi R, rồi L₂, cứ thế tới σ (Hình 2.6).

![Hình 2.6. Mạng sáu lớp dưới dạng hợp các hàm. Hộp đậm là hàm có tham số, hộp nhạt là hàm không có tham số; dòng dưới là số chiều vào → ra.](../../../figures/tieuluan/ch2_ml/ch2_chain.png){w=16}

Bảng 2.9. Từng hàm trong mạng.
| Hàm | Công thức | Làm gì | Đạo hàm dùng khi đi ngược | NumPy | Keras / PyTorch |
|---|---|---|---|---|---|
| L (tuyến tính) | L(a) = aW + b | trộn các đặc trưng theo trọng số học được | theo a: δWᵀ; theo W: aᵀδ; theo b: tổng δ | `a @ W + b` | `Dense(k)` / `nn.Linear(m, k)` |
| R (ReLU) | R(z) = max(0, z) | giữ giá trị dương, bỏ giá trị âm; tạo tính phi tuyến | 1 nếu z > 0, ngược lại 0 | `np.maximum(z, 0)` | `"relu"` / `nn.ReLU()` |
| σ (sigmoid) | σ(z) = 1/(1 + e⁻ᶻ) | đổi một số bất kỳ thành xác suất | σ(z)(1 − σ(z)); đi với BCE rút gọn thành p − y | `1/(1+np.exp(-z))` | `"sigmoid"` / `torch.sigmoid` |
| ℓ (mất mát) | BCE hoặc MSE | đo dự báo sai bao nhiêu | p − y hoặc 2(ŷ − y) | `bce(y, p)` | `"binary_crossentropy"` / `BCEWithLogitsLoss` |

Với bài toán hồi quy giá nhà, σ được thay bằng hàm đồng nhất và mất mát là MSE; năm lớp ẩn giữ nguyên. Số tham số của mạng BRFSS là {{v:deep2.layer_sum}} = {{v:deep.brfss.params}}.

Lan truyền ngược chính là **quy tắc chuỗi cho hàm hợp**: đạo hàm của f bằng tích đạo hàm của từng hàm, nhân từ ngoài vào trong. Vì vậy chỉ cần viết đúng phần tính xuôi và phần tính ngược của từng hàm ở Bảng 2.9 là ghép được mạng sâu tùy ý.

### 2.6.5. Ba cách cài đặt trên ba bộ dữ liệu

Cùng một mạng sáu lớp được viết ba lần (tệp `models.py`, `exp_deep.py`):

```
# 1. NumPy tự viết: tính xuôi qua sáu lớp, rồi đi ngược theo (2.6)–(2.8)
for W, b in params[:-1]:
    a = np.maximum(a @ W + b, 0)          # R ∘ L1 ... R ∘ L5
p = sigmoid(a @ W6 + b6)                  # σ ∘ L6
# 2. Keras
keras.Sequential([Input((52,)), Dense(64, "relu"), Dense(64, "relu"), Dense(32, "relu"),
                  Dense(32, "relu"), Dense(16, "relu"), Dense(1, "sigmoid")])
# 3. PyTorch
nn.Sequential(nn.Linear(52, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 32), nn.ReLU(),
              nn.Linear(32, 32), nn.ReLU(), nn.Linear(32, 16), nn.ReLU(), nn.Linear(16, 1))
```

Ba bản dùng chung trọng số khởi tạo He, thứ tự lô và Adam [@kingma2015adam] (η = 0,001); PyTorch [@paszke2019] và Keras [@chollet2015keras; @abadi2016] tự tính đạo hàm. Dữ liệu huấn luyện là {{v:deep.brfss.n_train}} người BRFSS, {{v:deep.nhanes.n_train}} người NHANES và {{v:deep.house.n_train}} căn nhà (lấy mẫu con để bản NumPy chạy nhanh).

Bảng 2.10. Mạng sáu lớp cài bằng ba cách, so với hai mốc, trên tập test của ba bộ dữ liệu.
{{t:deep2.compare}}

![Hình 2.7. Mất mát trên validation theo epoch của ba bản cài đặt trên ba bộ dữ liệu.](../../../figures/tieuluan/ch2_ml/ch2_deep_curves.png){w=16}

**Nhận xét.**

- **Ba cách cài cho kết quả tương đương** trên cả ba bộ: AUC {{v:deep.brfss.auc}} (BRFSS), {{v:deep.nhanes.auc}} (NHANES), R² {{v:deep.house.r2_log}} (giá nhà). Dự báo từng mẫu lệch nhau chút ít do làm tròn 32 và 64 bit tích lũy qua nhiều lần cập nhật. Thư viện không làm gì bí ẩn; chúng tự động hóa đúng các phép tính ở Bảng 2.9.
- **Mạng sâu không tự động thắng trên dữ liệu bảng.** HistGradientBoosting nhỉnh hơn trên BRFSS ({{v:deep.brfss.hgb.auc}}) và giá nhà ({{v:deep.house.hgb.r2_log}}); trên NHANES chỉ có vài nghìn người, hồi quy logistic ({{v:deep.nhanes.lin.auc}}) cũng có AUC cao hơn.
- **Ít dữ liệu thì quá khớp sớm.** Trên NHANES, mất mát validation thấp nhất ở khoảng epoch 3–7 rồi tăng lại, đúng dấu hiệu quá khớp ở mục 2.9.
- **Thời gian.** Với mạng nhỏ, bản NumPy không chậm hơn thư viện ({{v:deep.brfss.sec_numpy}} giây so với {{v:deep.brfss.sec_keras}} giây của Keras trên BRFSS); lợi thế của thư viện nằm ở mạng lớn và GPU.

:::question 5
Explain forward propagation and backpropagation in a neural network. How are gradients calculated and used to update the network parameters? (Lan truyền tiến và lan truyền ngược; gradient được tính và dùng để cập nhật tham số thế nào?)
:::

:::answer
**Lan truyền tiến:** dữ liệu đi từ lớp vào tới lớp ra. Ở mỗi lớp, Zˡ = Aˡ⁻¹Wˡ + bˡ và Aˡ = φ(Zˡ) (2.5); lớp ra cho dự báo ŷ, so với nhãn y bằng hàm mất mát L. Các Zˡ, Aˡ được lưu lại.

**Lan truyền ngược:** tính gradient của L theo mọi tham số bằng **quy tắc chuỗi**, đi ngược từ lớp ra. Đặt δˡ = ∂L/∂Zˡ:

- Lớp ra: δᴸ = ∂L/∂Aᴸ ⊙ φ′(Zᴸ); với sigmoid + BCE rút gọn thành δᴸ = p − y (2.9).
- Truyền ngược: δˡ⁻¹ = (δˡ(Wˡ)ᵀ) ⊙ φ′(Zˡ⁻¹); với ReLU, φ′ = 1 nếu z > 0, ngược lại 0 (2.7).
- Gradient tham số: ∂L/∂Wˡ = (Aˡ⁻¹)ᵀδˡ, ∂L/∂bˡ = tổng δˡ theo các mẫu (2.8).

Chi phí của lượt ngược chỉ cỡ một lượt tiến, nên tính được gradient cho hàng triệu tham số.

**Cập nhật:** θ ← θ − η·∂L/∂θ (gradient descent), hoặc biến thể như Adam dùng trung bình trượt của gradient và bình phương gradient để mỗi tham số có bước riêng. Lặp lại tiến → mất mát → ngược → cập nhật trên từng lô dữ liệu cho tới khi mất mát validation thôi giảm.

**Ví dụ tính tay:** nơ-ron sigmoid, x = 2, w = 0,5, b = −0,5, y = 1: p ≈ 0,622, L ≈ 0,474; δ = −0,378, ∂L/∂w = −0,756; sau một bước η = 0,1, w = 0,5756 và L giảm còn 0,407.

**Kiểm chứng trong đề tài:** bản NumPy tự viết qua được kiểm tra gradient số (sai số tương đối lớn nhất {{v:ch2.gc.max}} trên {{v:ch2.gc.n}} tham số). Cùng mạng sáu lớp cài bằng NumPy, Keras và PyTorch với chung khởi tạo cho AUC test {{v:deep.brfss.auc}} trên BRFSS và {{v:deep.nhanes.auc}} trên NHANES, R² {{v:deep.house.r2_log}} trên giá nhà (Bảng 2.10, Hình 2.7).
:::

## 2.7. Hàm mất mát

### 2.7.1. Ba hàm mất mát cơ bản

Hàm mất mát (loss function) đo mức sai của dự báo trên một mẫu; trung bình trên tập train là hàm mục tiêu mà thuật toán tối ưu cực tiểu. Nó phải phù hợp với kiểu đầu ra và có gradient dễ dùng. Ba hàm cơ bản:

$$ \mathrm{MSE}=\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2 $$ (2.10)

$$ \mathrm{BCE}=-\frac{1}{n}\sum_{i=1}^{n}\left[y_i\ln p_i+(1-y_i)\ln(1-p_i)\right] $$ (2.11)

$$ \mathrm{CCE}=-\frac{1}{n}\sum_{i=1}^{n}\sum_{k=1}^{K} y_{ik}\ln p_{ik},\qquad p_{ik}=\frac{e^{z_{ik}}}{\sum_{j} e^{z_{ij}}} $$ (2.12)

Cả ba đều xuất phát từ **ước lượng hợp lý cực đại**: MSE tương ứng giả định nhiễu Gauss quanh giá trị thật (hồi quy); BCE tương ứng nhãn tuân theo phân phối Bernoulli với xác suất p (phân loại nhị phân); CCE tương ứng phân phối phân loại (categorical) K lớp với softmax ở lớp ra (yᵢₖ = 1 nếu mẫu i thuộc lớp k) [@goodfellow2016; @bishop2024; @prince2023]. Khác biệt quan trọng nhất là **mức phạt dự báo tự tin nhưng sai**: với một người thực sự mắc bệnh (y = 1) mà mô hình cho p = 0,01, MSE phạt (1 − 0,01)² ≈ 0,98 (bị chặn trên bởi 1), còn BCE phạt −ln 0,01 ≈ 4,6 và tiến tới vô cùng khi p → 0 (Hình 2.8a).

### 2.7.2. Vì sao phân loại không nên dùng MSE

Với lớp ra sigmoid, gradient theo z của MSE có thêm thừa số σ′(z) = p(1 − p): ∂L/∂z = 2(p − y)·p(1 − p). Khi mô hình sai trầm trọng (y = 1 nhưng p ≈ 0), thừa số này gần 0 nên gradient **gần như biến mất** đúng lúc cần sửa nhiều nhất; còn BCE cho ∂L/∂z = p − y, lớn nhất khi sai nhất (Hình 2.8b). Thực nghiệm (Hình 2.8c): cùng mạng {{v:ch2.gd.n}} mẫu, cùng khởi tạo, cùng mini-batch GD η = 0,05, chỉ đổi hàm mất mát. Sau epoch đầu, AUC validation là {{v:ch2.loss.mse_auc1}} với MSE và {{v:ch2.loss.bce_auc1}} với BCE; sau 20 epoch là {{v:ch2.loss.mse_auc}} và {{v:ch2.loss.bce_auc}}. BCE trên validation (thước đo chất lượng xác suất) của mô hình học bằng MSE là {{v:ch2.loss.mse_bce}}, của mô hình học bằng BCE là {{v:ch2.loss.bce_bce}}.

![Hình 2.8. (a) Mức phạt của MSE và BCE cho một ca dương tính theo xác suất dự báo; (b) độ lớn gradient theo z: MSE triệt tiêu khi mô hình sai trầm trọng (p → 0); (c) AUC validation khi huấn luyện cùng mạng bằng MSE và bằng BCE.](../../../figures/tieuluan/ch2_ml/ch2_loss_functions.png){w=16}

### 2.7.3. Entropy chéo nhiều lớp: không / tiền tiểu đường / tiểu đường

BRFSS cho phép đặt bài toán ba lớp: không mắc, tiền tiểu đường (prediabetes), đã chẩn đoán tiểu đường. MLP 64–32 với lớp ra softmax 3 nơ-ron được huấn luyện bằng CCE (2.12); CCE trên test là {{v:ch2.cce.test}}. Lớp tiền tiểu đường chỉ chiếm {{v:ch2.cce.prior_pre}} tập train, nên quy tắc mặc định "chọn lớp có xác suất lớn nhất" gần như không bao giờ chọn nó (recall {{v:ch2.cce.pre_recall}}). Chia xác suất mỗi lớp cho tần suất của lớp đó (tương đương cân bằng lại tiên nghiệm) nâng recall lớp này lên {{v:ch2.cce.pre_recall_adj}}, đổi lại accuracy giảm (Bảng 2.11). Nhóm tiền tiểu đường còn khó vì nhiều người chưa từng được xét nghiệm: theo CDC phần lớn người tiền tiểu đường không biết mình mắc, nên nhãn khảo sát của nhóm này rất nhiễu.

Bảng 2.11. Phân loại ba lớp bằng softmax + CCE trên test BRFSS 2025.
{{t:ch2.three_class}}

Bảng 2.12. Hàm mất mát và ứng dụng phù hợp.
| Hàm mất mát | Lớp ra | Bài toán | Ứng dụng trong đề tài |
|---|---|---|---|
| MSE (2.10) | tuyến tính | hồi quy | giá nhà (MLP học log giá, Bảng 2.7); tỉ suất sinh lời cổ phiếu |
| BCE (2.11) | 1 nơ-ron sigmoid | phân loại nhị phân | mắc / không mắc tiểu đường; cổ phiếu tăng / giảm |
| CCE (2.12) | K nơ-ron softmax | phân loại K lớp | không / tiền tiểu đường / tiểu đường (Bảng 2.11); phân loại ảnh 10 lớp (Chương 3) |

:::question 6
What is a loss function? Explain the differences between Mean Squared Error (MSE), Binary Cross-Entropy, and Categorical Cross-Entropy. Give an appropriate application for each. (Hàm mất mát là gì? Khác biệt giữa MSE, BCE, CCE; ứng dụng phù hợp của mỗi hàm.)
:::

:::answer
**Hàm mất mát** đo mức sai giữa dự báo và nhãn trên một mẫu; trung bình của nó trên tập train là hàm mục tiêu mà quá trình huấn luyện cực tiểu, và gradient của nó là tín hiệu để sửa trọng số.

**Ba hàm (công thức 2.10–2.12):**

- **MSE** = trung bình (y − ŷ)², dùng với lớp ra tuyến tính cho **hồi quy**. Tương ứng giả định nhiễu Gauss; phạt sai số lớn nặng (bình phương) nên nhạy với ngoại lai. *Ứng dụng:* giá nhà; MLP của chương học MSE trên log(giá) và đạt MAPE {{v:ch2.house.mlp.mape}} (Bảng 2.7).
- **BCE** = −[y ln p + (1 − y) ln(1 − p)], dùng với 1 nơ-ron sigmoid cho **phân loại nhị phân**. Tương ứng phân phối Bernoulli; phạt rất nặng dự báo tự tin mà sai (p = 0,01 cho ca dương tính bị phạt 4,6 so với 0,98 của MSE). *Ứng dụng:* mắc / không mắc tiểu đường.
- **CCE** = −Σ_k y_k ln p_k với softmax, cho **phân loại nhiều lớp** loại trừ nhau. *Ứng dụng:* không / tiền tiểu đường / tiểu đường (Bảng 2.11), phân loại ảnh.

**Vì sao không dùng MSE cho phân loại:** với sigmoid, gradient của MSE theo z là 2(p − y)p(1 − p), gần 0 khi mô hình sai trầm trọng; gradient của BCE là p − y, lớn nhất khi sai nhất (Hình 2.8b). Thực nghiệm cùng mạng, cùng khởi tạo: sau epoch đầu AUC validation {{v:ch2.loss.mse_auc1}} (MSE) so với {{v:ch2.loss.bce_auc1}} (BCE); sau 20 epoch {{v:ch2.loss.mse_auc}} so với {{v:ch2.loss.bce_auc}}.

**Lưu ý với dữ liệu mất cân bằng:** CCE mặc định thiên về lớp đông; lớp tiền tiểu đường ({{v:ch2.cce.prior_pre}} dữ liệu) có recall {{v:ch2.cce.pre_recall}}, tăng lên {{v:ch2.cce.pre_recall_adj}} khi điều chỉnh theo tần suất lớp.
:::

## 2.8. Gradient descent và các biến thể

### 2.8.1. Gradient descent

Gradient ∇_θ L chỉ hướng làm mất mát tăng nhanh nhất; gradient descent bước một bước ngược hướng đó:

$$ \theta_{t+1}=\theta_t-\eta\,\nabla_{\theta}L(\theta_t) $$ (2.13)

**Tốc độ học** η (learning rate) quyết định độ dài bước. Với hàm lồi trơn có hằng số Lipschitz của gradient là β, chọn η ≤ 1/β đảm bảo mất mát giảm sau mỗi bước; η quá lớn làm bước "nhảy qua" đáy rồi dao động hoặc phân kỳ, η quá nhỏ hội tụ rất chậm hoặc mắc ở vùng phẳng [@ruder2016].

### 2.8.2. Ba biến thể theo kích thước lô

Ba biến thể chỉ khác ở **số mẫu dùng để ước lượng gradient** cho mỗi lần cập nhật:

$$ \text{Batch GD: } \nabla L=\frac{1}{n}\sum_{i=1}^{n}\nabla \ell_i;\qquad \text{SGD: } \nabla L\approx\nabla \ell_{i};\qquad \text{Mini-batch: } \nabla L\approx\frac{1}{|B|}\sum_{i\in B}\nabla \ell_i $$ (2.14)

- **Batch GD** dùng toàn bộ n mẫu: gradient chính xác, đường mất mát trơn, nhưng mỗi epoch chỉ cập nhật **một lần** và phải đọc hết dữ liệu mới bước được một bước; không khả thi khi dữ liệu không vừa bộ nhớ.
- **Stochastic GD (SGD)** dùng **một** mẫu ngẫu nhiên: n lần cập nhật mỗi epoch, rất rẻ mỗi bước nhưng gradient nhiễu, đường mất mát dao động; không tận dụng được tính toán vector hóa nên chậm theo thời gian thực. Nhiễu đôi khi có lợi vì giúp thoát cực tiểu nông.
- **Mini-batch GD** dùng lô |B| mẫu (thường 32–1.024): cân bằng giữa hai cực, tận dụng phép nhân ma trận của CPU/GPU; là lựa chọn mặc định trong học sâu. Lô quá lớn có xu hướng hội tụ vào cực tiểu "nhọn", tổng quát hóa kém hơn [@keskar2017].

Các bộ tối ưu hiện đại (momentum, RMSProp, Adam) đều là mini-batch GD có thêm cơ chế điều chỉnh hướng và độ dài bước cho từng tham số; Adam [@kingma2015adam] được dùng cho các MLP chính của chương.

### 2.8.3. Thực nghiệm

Mạng {{v:ch2.diab.n_feat_full}}–16–1 cài bằng NumPy, {{v:ch2.gd.n}} người train, cùng khởi tạo, cùng η = 0,05, 20 epoch, chỉ đổi kích thước lô; mất mát đo trên 20.000 người validation (Bảng 2.13, Hình 2.9).

Bảng 2.13. So sánh ba biến thể gradient descent (cùng η = 0,05, BCE validation ban đầu {{v:ch2.gd.init}}).
{{t:ch2.gd}}

![Hình 2.9. Batch, mini-batch và stochastic GD với cùng η = 0,05: (a) mất mát validation theo epoch, đường SGD răng cưa do gradient từng mẫu nhiễu; (b) theo thời gian huấn luyện (thang log).](../../../figures/tieuluan/ch2_ml/ch2_gd_variants.png){w=16}

Sau 20 epoch, batch GD mới cập nhật 20 lần nên mất mát giảm chậm nhất (từ {{v:ch2.gd.init}} xuống {{v:ch2.gd.batch_final}}, vẫn còn xa mức của hai biến thể kia); mini-batch đạt {{v:ch2.gd.mini_final}} trong {{v:ch2.gd.mini_time}} giây; SGD đạt {{v:ch2.gd.sgd_final}} nhưng tốn {{v:ch2.gd.sgd_time}} giây vì 400.000 lần cập nhật từng mẫu một trong vòng lặp Python. Để batch GD đạt cùng mức, cần tăng η hoặc chạy hàng trăm epoch.

**Ảnh hưởng của tốc độ học** (Bảng 2.14, Hình 2.10): cùng mini-batch 64, η trải từ 0,0005 đến 5.

Bảng 2.14. Mini-batch GD với các tốc độ học khác nhau.
{{t:ch2.lr}}

![Hình 2.10. Mất mát validation theo epoch với năm tốc độ học: η quá nhỏ học rất chậm, η vừa phải hội tụ tốt, η quá lớn làm mất mát dao động và dừng ở mức cao hơn.](../../../figures/tieuluan/ch2_ml/ch2_learning_rate.png){w=13}

:::question 7
Explain Gradient Descent and its variants: Batch Gradient Descent, Stochastic Gradient Descent, and Mini-Batch Gradient Descent. What is the role of the learning rate? (Gradient descent và các biến thể batch, stochastic, mini-batch; vai trò của tốc độ học.)
:::

:::answer
**Gradient descent:** lặp θ ← θ − η∇L(θ) (2.13). Gradient chỉ hướng mất mát tăng nhanh nhất nên bước ngược hướng đó làm mất mát giảm; lặp đến khi mất mát validation thôi giảm.

**Ba biến thể khác nhau ở số mẫu dùng ước lượng gradient mỗi lần cập nhật (2.14):**

- **Batch GD:** toàn bộ n mẫu. Gradient chính xác, đường mất mát trơn; nhưng mỗi epoch chỉ một lần cập nhật, tốn bộ nhớ, chậm với dữ liệu lớn.
- **SGD:** một mẫu. n lần cập nhật mỗi epoch, mỗi bước rẻ nhưng nhiễu, dao động; không tận dụng được tính toán ma trận.
- **Mini-batch GD:** lô 32–1.024 mẫu. Cân bằng giữa độ chính xác của gradient và số lần cập nhật, tận dụng phần cứng; là mặc định trong học sâu (Adam, RMSProp đều chạy theo lô nhỏ).

**Thực nghiệm (Bảng 2.13, Hình 2.9):** cùng mạng, cùng η = 0,05, 20 epoch trên {{v:ch2.gd.n}} người BRFSS. Batch GD chỉ cập nhật 20 lần, BCE validation còn {{v:ch2.gd.batch_final}} (ban đầu {{v:ch2.gd.init}}); mini-batch 64 đạt {{v:ch2.gd.mini_final}} trong {{v:ch2.gd.mini_time}} giây; SGD đạt {{v:ch2.gd.sgd_final}} nhưng mất {{v:ch2.gd.sgd_time}} giây và đường mất mát dao động.

**Vai trò của tốc độ học η:** quyết định độ dài bước. η quá nhỏ: hội tụ rất chậm; η vừa: giảm nhanh và ổn định; η quá lớn: nhảy qua đáy, dao động, dừng ở mức mất mát cao hơn hoặc phân kỳ (Bảng 2.14, Hình 2.10: η từ 0,0005 đến 5; η = 0,05 tốt nhất, η = 5 dao động mạnh). Trong thực tế η được chọn trên validation, thường kèm lịch giảm dần (learning-rate schedule) hoặc dùng bộ tối ưu thích nghi như Adam.
:::

## 2.9. Quá khớp, thiếu khớp và chính quy hóa

### 2.9.1. Hai kiểu thất bại

**Thiếu khớp (underfitting)**: mô hình quá đơn giản, sai nhiều **ngay cả trên train**; ví dụ dự báo giá nhà bằng một hằng số. **Quá khớp (overfitting)**: mô hình quá phức tạp so với lượng dữ liệu, học thuộc cả nhiễu của train: sai số train rất nhỏ nhưng sai số trên dữ liệu mới lớn. Về lý thuyết, sai số kỳ vọng phân rã thành độ chệch bình phương (bias², do mô hình quá đơn giản), phương sai (variance, do mô hình nhạy với mẫu train cụ thể) và nhiễu không giảm được; tăng độ phức tạp làm giảm bias nhưng tăng variance [@hastie2009].

Hình 2.11 minh họa điều đó trên bài toán giá nhà: cây quyết định dự báo log(giá nhà) với độ sâu tăng dần (200 nghìn căn train). Độ sâu 1 sai như nhau trên train và validation (RMSE {{v:ch2.tree.d1_train}} và {{v:ch2.tree.d1_val}}): thiếu khớp. Validation tốt nhất ở độ sâu {{v:ch2.tree.best_depth}} (RMSE {{v:ch2.tree.best_val}}). Ở độ sâu {{v:ch2.tree.deep_depth}}, cây có {{v:ch2.tree.deep_leaves}} lá, gần như mỗi lá một căn: RMSE train chỉ còn {{v:ch2.tree.deep_train}} nhưng validation tăng lên {{v:ch2.tree.deep_val}}: quá khớp.

![Hình 2.11. Sai số train và validation của cây quyết định theo độ sâu: bên trái đường đứt nét là thiếu khớp, bên phải là quá khớp.](../../../figures/tieuluan/ch2_ml/ch2_tree_depth.png){w=13}

### 2.9.2. Vai trò của ba tập dữ liệu

Chỉ nhìn sai số train không phát hiện được quá khớp. **Validation** là dữ liệu mô hình không học, dùng để đo khoảng cách train – validation và để chọn độ phức tạp, siêu tham số, thời điểm dừng. Vì mọi lựa chọn đó đều "nhìn" validation, kết quả trên validation cũng lạc quan một chút; **test** được giữ kín đến cuối để có ước lượng không thiên lệch. Với dữ liệu nhỏ có thể thay validation cố định bằng kiểm định chéo k phần.

### 2.9.3. Chính quy hóa

**L2 (weight decay)** cộng thêm phạt độ lớn trọng số vào mất mát, kéo trọng số về gần 0, làm hàm dự báo trơn hơn:

$$ L_{\mathrm{reg}}=L+\frac{\lambda}{2}\sum_{l}\| \mathbf{W}^{l}\|_2^2\quad\Rightarrow\quad \mathbf{W}\leftarrow \mathbf{W}-\eta\left(\nabla_{\mathbf{W}} L+\lambda\mathbf{W}\right) $$ (2.15)

(với Adam, cách tách weight decay khỏi gradient của AdamW cho kết quả ổn định hơn [@loshchilov2019]). L1 thay bình phương bằng trị tuyệt đối, đẩy nhiều trọng số về đúng 0.

**Dropout** [@srivastava2014]: trong mỗi bước huấn luyện, mỗi nơ-ron ẩn bị "tắt" với xác suất p (đầu ra nhân với mặt nạ ngẫu nhiên m ~ Bernoulli(1 − p) rồi chia cho 1 − p); khi dự báo thì dùng cả mạng. Mạng không thể dựa vào một vài nơ-ron cụ thể, tương đương huấn luyện đồng thời rất nhiều mạng con rồi lấy trung bình.

**Dừng sớm (early stopping)** [@prechelt1998]: theo dõi mất mát validation sau mỗi epoch, dừng khi nó không cải thiện trong `patience` epoch liên tiếp và khôi phục trọng số tốt nhất. Đây là cách chính quy hóa rẻ nhất và được dùng cho mọi MLP chính của chương.

Ngoài ra còn tăng dữ liệu, giảm kích thước mạng, chuẩn hóa theo lô (batch normalization) [@ioffe2015].

### 2.9.4. Thực nghiệm chính quy hóa

Để quá khớp lộ rõ, một MLP lớn 256–256 (khoảng 80 nghìn tham số) được huấn luyện trên chỉ {{v:ch2.reg.n}} người BRFSS 2025 trong tối đa 150 epoch (Adam, lô 64), với năm cấu hình (Bảng 2.15, Hình 2.12).

Bảng 2.15. MLP 256–256 trên {{v:ch2.reg.n}} người: ảnh hưởng của chính quy hóa (validation và test BRFSS 2025 đầy đủ).
{{t:ch2.reg}}

![Hình 2.12. (a) Không chính quy hóa: mất mát train giảm mãi trong khi validation chạm đáy rồi tăng, dấu hiệu điển hình của quá khớp; (b) mất mát validation của năm cấu hình.](../../../figures/tieuluan/ch2_ml/ch2_regularization.png){w=16}

Không chính quy hóa, mất mát validation nhỏ nhất ngay ở epoch {{v:ch2.reg.base_best}} rồi tăng liên tục; ở epoch cuối BCE train chỉ còn {{v:ch2.reg.base_train}} nhưng BCE validation lên {{v:ch2.reg.base_val_end}}, AUC train {{v:ch2.reg.base_train_auc}} so với AUC test {{v:ch2.reg.base_auc}}: mạng đã học thuộc 3.000 người. L2 (λ = 10⁻³) và dropout (p = 0,5) làm chậm và giảm mức quá khớp (BCE validation cuối {{v:ch2.reg.l2_val_end}} và {{v:ch2.reg.drop_val_end}}, AUC test {{v:ch2.reg.l2_auc}} và {{v:ch2.reg.drop_auc}}), nhưng với một mạng 80 nghìn tham số trên 3.000 mẫu và 150 epoch, chúng **không đủ** để ngăn quá khớp; cần λ hoặc p lớn hơn, hoặc mạng nhỏ hơn. Dừng sớm hiệu quả rõ rệt nhất: dừng sau {{v:ch2.reg.es_epochs}} epoch, khôi phục trọng số của epoch {{v:ch2.reg.es_best}}, AUC test {{v:ch2.reg.es_auc}}; kết hợp cả ba cho AUC {{v:ch2.reg.all_auc}}. Mức này gần với MLP huấn luyện trên toàn bộ {{v:ch2.diab.n_train}} người (AUC {{v:ch2.diab.mlp.auc}}), cho thấy với dữ liệu bảng ít đặc trưng, 3.000 mẫu đã chứa phần lớn thông tin, miễn là không để mạng học thuộc. Bài học thực hành: dừng sớm theo validation là chính quy hóa mặc định nên luôn bật; L2 và dropout cần được chỉnh cường độ trên validation.

:::question 8
What are overfitting and underfitting? Explain the use of training, validation, and testing datasets. Discuss regularization, dropout, and early stopping. (Quá khớp và thiếu khớp; vai trò tập train, validation, test; chính quy hóa, dropout, dừng sớm.)
:::

:::answer
**Thiếu khớp:** mô hình quá đơn giản, sai nhiều trên cả train lẫn dữ liệu mới (độ chệch cao). **Quá khớp:** mô hình quá phức tạp so với dữ liệu, học thuộc nhiễu: sai số train rất nhỏ nhưng sai số dữ liệu mới lớn (phương sai cao). Ví dụ của đề tài (Hình 2.11): cây quyết định dự báo giá nhà, độ sâu 1 có RMSE log {{v:ch2.tree.d1_train}} (train) và {{v:ch2.tree.d1_val}} (validation): thiếu khớp; độ sâu {{v:ch2.tree.best_depth}} tốt nhất ({{v:ch2.tree.best_val}}); độ sâu {{v:ch2.tree.deep_depth}} có train {{v:ch2.tree.deep_train}} nhưng validation {{v:ch2.tree.deep_val}}: quá khớp.

**Ba tập dữ liệu:** **train** để học tham số; **validation** để phát hiện quá khớp và chọn siêu tham số, độ phức tạp, ngưỡng, thời điểm dừng; **test** giữ kín, dùng một lần để báo cáo hiệu quả trên dữ liệu mới. Dùng test để chọn mô hình sẽ làm kết quả lạc quan sai.

**Chính quy hóa:** mọi kỹ thuật làm giảm quá khớp.

- **L2 / weight decay:** cộng (λ/2)‖W‖² vào mất mát (2.15), kéo trọng số nhỏ lại, hàm dự báo trơn hơn.
- **Dropout:** khi huấn luyện, tắt ngẫu nhiên mỗi nơ-ron ẩn với xác suất p; mạng không phụ thuộc vào vài nơ-ron, tương đương trung bình nhiều mạng con. Khi dự báo dùng cả mạng.
- **Dừng sớm:** theo dõi mất mát validation, dừng khi không cải thiện sau `patience` epoch, lấy lại trọng số tốt nhất.

**Thực nghiệm (Bảng 2.15, Hình 2.12):** MLP 256–256 trên {{v:ch2.reg.n}} người BRFSS. Không chính quy hóa: validation tốt nhất ở epoch {{v:ch2.reg.base_best}} rồi tăng; sau 150 epoch BCE train {{v:ch2.reg.base_train}}, validation {{v:ch2.reg.base_val_end}}, AUC test {{v:ch2.reg.base_auc}}. L2 và dropout giảm quá khớp nhưng ở cường độ đã chọn chưa đủ (AUC test {{v:ch2.reg.l2_auc}}, {{v:ch2.reg.drop_auc}}); dừng sớm dừng sau {{v:ch2.reg.es_epochs}} epoch với AUC test {{v:ch2.reg.es_auc}}, kết hợp cả ba đạt {{v:ch2.reg.all_auc}}.
:::

## 2.10. Đánh giá mô hình phân loại

### 2.10.1. Ma trận nhầm lẫn và các chỉ số

Với phân loại nhị phân ở một ngưỡng t (dự báo "dương" khi p ≥ t), mọi mẫu rơi vào một trong bốn ô của **ma trận nhầm lẫn** (confusion matrix): TP (mắc, đoán mắc), FN (mắc, đoán không: **bỏ sót**), FP (không mắc, đoán mắc: **báo động nhầm**), TN (không mắc, đoán không). Các chỉ số:

$$ \mathrm{Accuracy}=\frac{TP+TN}{TP+TN+FP+FN},\quad \mathrm{Precision}=\frac{TP}{TP+FP},\quad \mathrm{Recall}=\frac{TP}{TP+FN},\quad F_1=\frac{2\cdot\mathrm{Precision}\cdot\mathrm{Recall}}{\mathrm{Precision}+\mathrm{Recall}} $$ (2.16)

Precision trả lời "trong số người bị cảnh báo, bao nhiêu người thực sự mắc"; recall (độ nhạy) trả lời "trong số người mắc, bao nhiêu người được phát hiện"; F1 là trung bình điều hòa, chỉ cao khi cả hai cùng cao. Specificity = TN/(TN + FP) là tỉ lệ người khỏe được xác nhận đúng. Hai chỉ số **không phụ thuộc ngưỡng**: **AUC** (diện tích dưới đường ROC vẽ recall theo tỉ lệ dương tính giả), bằng xác suất một người mắc ngẫu nhiên được mô hình chấm điểm cao hơn một người không mắc ngẫu nhiên [@hanley1982]; và **PR-AUC** (diện tích dưới đường precision – recall), nhạy hơn với lớp hiếm vì baseline của nó bằng tỉ lệ dương tính chứ không phải 0,5 [@saito2015; @davis2006].

### 2.10.2. Accuracy đánh lừa trên dữ liệu mất cân bằng

Trên test BRFSS 2025 chỉ {{v:ch2.diab.rate_test}} người mắc. Mô hình "luôn đoán không" đạt accuracy **{{v:ch2.diab.base.acc}}** mà không phát hiện được ai: {{v:ch2.diab.base.fn}} người bệnh bị bỏ sót, recall = 0, F1 = 0 (Hình 2.13a). Mọi mô hình đều phải được so với con số này, và phải được đánh giá bằng recall, precision, F1, AUC, PR-AUC chứ không chỉ accuracy [@chicco2020].

![Hình 2.13. Ma trận nhầm lẫn trên test BRFSS 2025 (số người và tỉ lệ theo hàng): (a) mô hình luôn đoán "không" có accuracy cao nhưng bỏ sót mọi người bệnh; (b) mô hình tốt nhất với ngưỡng chọn trên validation.](../../../figures/tieuluan/ch2_ml/ch2_confusion.png){w=15}

Bảng 2.16. Phân loại tiểu đường trên test BRFSS 2025 ({{v:ch2.diab.n_test}} người, {{v:ch2.diab.n_feat_full}} đặc trưng); ngưỡng của mỗi mô hình chọn trên validation để F1 lớn nhất.
{{t:ch2.diab_models}}

![Hình 2.14. Đường ROC (a) và Precision–Recall (b) trên test BRFSS 2025. Đường nét đứt là đoán ngẫu nhiên; với PR, mức đoán ngẫu nhiên bằng tỉ lệ người mắc.](../../../figures/tieuluan/ch2_ml/ch2_roc_pr.png){w=16}

Mô hình tốt nhất theo PR-AUC trên validation là **{{v:ch2.diab.best}}**: AUC {{v:ch2.diab.dep.auc}}, PR-AUC {{v:ch2.diab.dep.pr_auc}}. MLP cho kết quả ngang bằng (AUC {{v:ch2.diab.mlp.auc}}, F1 {{v:ch2.diab.mlp.f1}}), hồi quy logistic chỉ thấp hơn một chút (AUC {{v:ch2.diab.lr.auc}}): với các đặc trưng khảo sát chủ yếu là câu có/không, quan hệ gần tuyến tính trên thang log-odds và không còn nhiều cấu trúc phi tuyến để mô hình phức tạp khai thác. Giữa hai mô hình ngang nhau, {{v:ch2.diab.deployed}} được chọn để triển khai vì gói gọn cùng bộ tiền xử lý thành một pipeline sklearn và huấn luyện trong {{v:ch2.diab.hgb_fit}} giây trên CPU. Mức AUC khoảng 0,8 phù hợp với các nghiên cứu trước trên BRFSS [@xie2019brfss]; câu trả lời khảo sát không thể thay xét nghiệm máu.

### 2.10.3. Ngưỡng quyết định và trọng số lớp

Ngưỡng mặc định 0,5 không phù hợp với lớp hiếm: ở ngưỡng này mô hình {{v:ch2.diab.deployed}} chỉ phát hiện {{v:ch2.diab.dep05.recall_pct}} số người bệnh (Bảng 2.17). Hình 2.15 vẽ precision, recall và F1 theo ngưỡng trên **validation**; ngưỡng làm F1 lớn nhất là {{v:ch2.diab.dep.thr}}. Áp ngưỡng này lên test: recall tăng lên {{v:ch2.diab.dep.recall_pct}}, precision {{v:ch2.diab.dep.prec_pct}}, accuracy {{v:ch2.diab.dep.acc}}, tức **thấp hơn** baseline "luôn đoán không" nhưng hữu ích hơn hẳn (Hình 2.13b). Trong sàng lọc y tế, ngưỡng nên chọn theo chi phí: nếu bỏ sót một người bệnh tốn kém gấp nhiều lần một xét nghiệm A1C thừa, có thể hạ ngưỡng thấp hơn nữa để đổi precision lấy recall.

Bảng 2.17. Cùng các mô hình nhưng dùng ngưỡng mặc định 0,5 (test BRFSS 2025).
{{t:ch2.diab_at05}}

Cách thứ hai là **trọng số lớp** (class weight): nhân mất mát của mỗi ca dương với n_âm/n_dương để hai lớp đóng góp ngang nhau. Hồi quy logistic có trọng số lớp, ở ngưỡng 0,5, có recall {{v:ch2.diab.lrw.recall05}} nhưng precision chỉ {{v:ch2.diab.lrw.prec05}}; sau khi chọn ngưỡng trên validation, F1 của nó ({{v:ch2.diab.lrw.f1}}) gần như bằng bản không trọng số. Nói cách khác, với mô hình cho xác suất xếp hạng tốt, trọng số lớp và dịch ngưỡng có tác dụng tương đương; trọng số lớp còn làm xác suất bị **lệch lên** (không còn là xác suất hiệu chỉnh), nên chương ưu tiên giữ mô hình không trọng số và chọn ngưỡng.

![Hình 2.15. Precision, recall và F1 theo ngưỡng quyết định trên validation BRFSS 2025; đường đứt nét là ngưỡng được chọn, đường chấm là ngưỡng mặc định 0,5.](../../../figures/tieuluan/ch2_ml/ch2_threshold.png){w=13}


:::question 9
How do you evaluate a classification model? Explain accuracy, precision, recall, F1-score, and confusion matrix. Why can accuracy be misleading for imbalanced diabetes datasets? (Đánh giá mô hình phân loại; accuracy, precision, recall, F1, ma trận nhầm lẫn; vì sao accuracy đánh lừa với dữ liệu tiểu đường mất cân bằng?)
:::

:::answer
**Ma trận nhầm lẫn** đếm bốn loại kết quả ở một ngưỡng: TP (mắc, đoán mắc), FN (mắc, đoán không: bỏ sót), FP (không mắc, đoán mắc: báo nhầm), TN. Từ đó (công thức 2.16):

- **Accuracy** = (TP + TN)/tổng: tỉ lệ đoán đúng chung.
- **Precision** = TP/(TP + FP): trong số người bị cảnh báo, bao nhiêu người thật sự mắc.
- **Recall** = TP/(TP + FN): trong số người mắc, bao nhiêu người được phát hiện; quan trọng nhất trong sàng lọc.
- **F1** = trung bình điều hòa của precision và recall.
- Thêm **AUC** và **PR-AUC**, không phụ thuộc ngưỡng; PR-AUC phù hợp hơn khi lớp dương hiếm.

**Vì sao accuracy đánh lừa:** trên test BRFSS 2025 chỉ {{v:ch2.diab.rate_test}} người mắc. Mô hình "luôn đoán không" đạt accuracy {{v:ch2.diab.base.acc}} nhưng bỏ sót toàn bộ {{v:ch2.diab.base.fn}} người bệnh (recall = 0, Hình 2.13a). Accuracy bị chi phối bởi lớp đông nên không phản ánh khả năng tìm người bệnh.

**Kết quả của đề tài (Bảng 2.16):** {{v:ch2.diab.deployed}} có AUC {{v:ch2.diab.dep.auc}}, PR-AUC {{v:ch2.diab.dep.pr_auc}}. Ở ngưỡng 0,5 nó chỉ phát hiện {{v:ch2.diab.dep05.recall_pct}} người bệnh. Chọn ngưỡng {{v:ch2.diab.dep.thr}} trên validation (F1 lớn nhất, Hình 2.15) và áp lên test: TP = {{v:ch2.diab.dep.tp}}, FN = {{v:ch2.diab.dep.fn}}, FP = {{v:ch2.diab.dep.fp}}, TN = {{v:ch2.diab.dep.tn}}; recall {{v:ch2.diab.dep.recall}}, precision {{v:ch2.diab.dep.precision}}, F1 {{v:ch2.diab.dep.f1}}, accuracy {{v:ch2.diab.dep.acc}}: accuracy **thấp hơn** baseline nhưng mô hình hữu ích hơn hẳn.

**Cách xử lý mất cân bằng:** báo cáo recall, precision, F1, PR-AUC; chọn ngưỡng trên validation theo chi phí sai lầm; hoặc dùng trọng số lớp (hồi quy logistic có trọng số lớp cho recall {{v:ch2.diab.lrw.recall05}} ở ngưỡng 0,5, nhưng precision chỉ {{v:ch2.diab.lrw.prec05}}).
:::

## 2.11. So sánh ứng dụng và triển khai mô hình

### 2.11.1. Phân loại và hồi quy trong ứng dụng thực tế

Bảng 2.18 so sánh hai bài toán của chương ở góc độ sử dụng. Khác biệt lớn nhất không nằm ở thuật toán (cùng một HistGradientBoosting hay MLP giải được cả hai) mà ở **cách đầu ra được dùng để ra quyết định**: phân loại cần một ngưỡng và một chính sách hành động; hồi quy cần đi kèm mức sai số để người dùng biết tin đến đâu.

Bảng 2.18. Phân loại và hồi quy trong hai ứng dụng của chương.
| Tiêu chí | Sàng lọc tiểu đường (phân loại) | Định giá nhà (hồi quy) |
|---|---|---|
| Đầu ra cho người dùng | xác suất + nhãn "nguy cơ cao" theo ngưỡng {{v:ch2.diab.dep.thr}} | giá dự báo (USD) |
| Quyết định đi kèm | có mời đi xét nghiệm A1C không | rao bán / trả giá bao nhiêu, cho vay bao nhiêu |
| Chi phí sai lầm | bất đối xứng: bỏ sót nặng hơn báo nhầm | gần đối xứng, tính theo USD hoặc % |
| Thước đo chính | AUC {{v:ch2.diab.dep.auc}}, PR-AUC {{v:ch2.diab.dep.pr_auc}}, recall {{v:ch2.diab.dep.recall}} | MAE {{v:ch2.house.hgb.mae}}, MAPE {{v:ch2.house.hgb.mape}} |
| Yêu cầu thêm | xác suất phải hiệu chỉnh tốt, giải thích được cho bác sĩ | khoảng dự báo, cập nhật theo thị trường |
| Rủi ro khi dữ liệu thay đổi | tỉ lệ bệnh và phân bố đặc trưng đổi theo năm | giá thị trường tăng/giảm theo tháng |

### 2.11.2. Đóng gói mô hình thành API

Một mô hình chỉ có giá trị khi ứng dụng khác gọi được nó. Quy trình triển khai của chương:

1. **Lưu mô hình cùng bộ tiền xử lý** thành một khối duy nhất (`joblib`): với tiểu đường là pipeline sklearn "điền thiếu → one-hot → chuẩn hóa → {{v:ch2.diab.deployed}}" ({{v:ch2.diab.n_feat_full}} đặc trưng, tệp {{v:ch2.api.size_diab}} KB) kèm ngưỡng và số phiên bản; với giá nhà là bảng mã hóa mã bưu chính, thành phố và mô hình HistGradientBoosting (tệp {{v:ch2.api.size_house}} KB). Lưu tách rời mô hình và tiền xử lý là nguồn lỗi kinh điển: dự báo trên dữ liệu được xử lý khác lúc huấn luyện (training–serving skew).
2. **Viết API** bằng FastAPI [@fastapi2026] (tệp `tieuluan/ch2_ml/api.py`): mô hình được nạp **một lần** khi máy chủ khởi động; mỗi yêu cầu JSON được kiểm tra kiểu và miền giá trị bằng Pydantic trước khi vào mô hình. Ví dụ:

```
POST /predict/diabetes
{"age_code": 10, "sex": "male", "bmi": 31.2, "general_health": 3, "high_blood_pressure": 1,
 "high_cholesterol": 1, "physical_activity": 0, "smoker_status": "former", ...}
→ {"probability": ..., "high_risk": true, "threshold": ..., "model_version": "diabetes-1",
   "note": "Ước lượng sàng lọc từ khảo sát, không thay thế xét nghiệm A1C/đường huyết."}
```

3. **Đo độ trễ**: máy chủ uvicorn chạy ở tiến trình riêng; một máy khách gửi tuần tự {{v:ch2.lat.n}} yêu cầu cho mỗi điểm cuối, nội dung là các bản ghi của tập test (Bảng 2.19). Yêu cầu sai (BMI âm) bị từ chối với mã HTTP {{v:ch2.api.invalid_code}} trước khi chạm tới mô hình.

Bảng 2.19. Độ trễ phục vụ (mili giây) trên CPU, máy chủ và máy khách cùng một máy; "trong tiến trình" là gọi thẳng hàm dự báo, chưa qua HTTP; khi đo, máy đồng thời chạy các thí nghiệm khác nên số liệu là cận trên.
{{t:ch2.latency}}

Gọi thẳng hàm dự báo trong cùng tiến trình Python (gồm dựng bảng một dòng, tiền xử lý và mô hình, chưa có HTTP) mất khoảng {{v:ch2.lat.diabetes.inproc}} ms (tiểu đường) và {{v:ch2.lat.house.inproc}} ms (giá nhà); qua HTTP, độ trễ trung vị là {{v:ch2.lat.diabetes.p50}} ms và {{v:ch2.lat.house.p50}} ms, phần chênh là chi phí mạng nội bộ, phân tích và kiểm tra JSON. Phần lớn thời gian nằm ở việc dựng bảng pandas và tiền xử lý cho **một** dòng, không phải ở phép tính của cây; muốn nhanh hơn có thể gom nhiều yêu cầu thành lô hoặc viết tiền xử lý bằng NumPy thuần. Một chi tiết vận hành đáng chú ý: thư viện cây mặc định dùng mọi luồng CPU cho mỗi lần dự báo; với một dòng dữ liệu trên máy đang bận, các luồng chờ nhau làm độ trễ tăng vọt, nên API giới hạn một luồng mỗi tiến trình và mở rộng bằng nhiều tiến trình. Với ứng dụng web, độ trễ cỡ này là chấp nhận được.

### 2.11.3. Thách thức khi triển khai: trôi dữ liệu và hiệu chỉnh

Bài toán tiểu đường được thiết kế để đo trực tiếp thách thức lớn nhất: **mô hình học trên năm 2025 có còn đúng với năm khác không?** BRFSS chỉ hỏi về huyết áp cao và cholesterol cao vào **năm lẻ**; năm 2024 hai cột này trống hoàn toàn. Đây là tình huống rất thực tế (một trường dữ liệu biến mất sau khi hệ thống nguồn thay đổi). Cách xử lý trung thực là huấn luyện thêm một **mô hình đặc trưng chung** chỉ dùng {{v:ch2.diab.n_feat_common}} đặc trưng có ở cả hai năm, chọn ngưỡng trên validation 2025, rồi chấm trên test 2025 và toàn bộ {{v:ch2.diab.n_test2024}} người của 2024 (Bảng 2.20).

Bảng 2.20. Kiểm định theo thời gian: mô hình đặc trưng chung học trên BRFSS 2025, chấm trên test 2025 và toàn bộ BRFSS 2024 (ngưỡng chọn trên validation 2025).
{{t:ch2.diab_temporal}}

Bỏ hai câu hỏi huyết áp và cholesterol làm AUC giảm khoảng {{v:ch2.diab.common.auc_drop_bp}}, cho thấy giá trị của hai đặc trưng này. Với {{v:ch2.diab.common.best}}, AUC 2025 là {{v:ch2.diab.common.auc25}} và AUC 2024 là {{v:ch2.diab.common.auc24}}; F1 từ {{v:ch2.diab.common.f125}} sang {{v:ch2.diab.common.f124}}. Khả năng **xếp hạng** được giữ vững qua năm. Hình 2.16b đo độ trôi phân bố từng đặc trưng bằng chỉ số ổn định quần thể (PSI), một trong các phép kiểm tra dịch chuyển dữ liệu đơn giản và phổ biến [@rabanser2019]:

$$ \mathrm{PSI}=\sum_{b}\left(q_b-p_b\right)\ln\frac{q_b}{p_b} $$ (2.17)

với p(b), q(b) là tỉ lệ mẫu rơi vào nhóm b của năm 2025 và 2024; theo thông lệ, PSI dưới 0,1 là ổn định, 0,1–0,25 là trôi vừa, trên 0,25 là trôi mạnh. Kết quả: đặc trưng trôi nhiều nhất là `{{v:ch2.drift.max_feat}}` với PSI chỉ {{v:ch2.drift.max_psi}}, thấp hơn ngưỡng 0,1 khoảng {{v:ch2.drift.times_below}} lần; tỉ lệ tiểu đường có trọng số khảo sát là {{v:ch2.prev.w25}} (2025) và {{v:ch2.prev.w24}} (2024). Giữa hai năm liền kề, dân số Hoa Kỳ gần như không đổi về các đặc trưng này, nên **trôi dữ liệu không đáng kể**; khó khăn chính của năm 2024 là **mất hai trường dữ liệu**, không phải dịch chuyển phân bố. Về **hiệu chỉnh xác suất** [@guo2017calibration; @vancalster2019] (Hình 2.16a), xác suất dự báo trung bình trên test 2025 là {{v:ch2.cal.p25}} so với tỉ lệ thật {{v:ch2.cal.r25}}; trên 2024 là {{v:ch2.cal.p24}} so với {{v:ch2.cal.r24}}. Đường hiệu chỉnh của hai năm gần như nằm trên đường chéo. Bác sĩ đọc "xác suất 30%" như một rủi ro thật, nên kiểm tra hiệu chỉnh trên dữ liệu mới là bắt buộc trước khi dùng con số xác suất cho tư vấn; kết quả ở đây cho thấy mô hình học năm 2025 dùng được cho năm 2024 mà không cần hiệu chỉnh lại.

![Hình 2.16. (a) Độ hiệu chỉnh: tỉ lệ mắc thực tế theo từng nhóm xác suất dự báo, trên test 2025 và toàn bộ 2024; (b) PSI của 10 đặc trưng trôi nhiều nhất giữa BRFSS 2025 và 2024, mọi giá trị đều nhỏ hơn ngưỡng 0,1 hàng chục lần.](../../../figures/tieuluan/ch2_ml/ch2_calibration_drift.png){w=16}

Bài toán giá nhà cho bài học ngược lại (Bảng 2.8): các đặc trưng không đổi, nhưng **quan hệ giữa đặc trưng và nhãn** thay đổi (trôi khái niệm, concept drift): cùng một căn nhà, tháng sau đắt hơn tháng trước. Độ chính xác tương đối vẫn tốt nhưng mô hình **lệch có hệ thống**, dự báo thấp khoảng {{v:ch2.house.t.hgb.under}}. Trong tài chính, mô hình định giá phải được huấn luyện lại thường xuyên hoặc hiệu chỉnh theo chỉ số giá.

Tổng hợp các thách thức khi đưa mô hình học sâu ra một ứng dụng web hay API thật [@sculley2015; @paleyes2022; @kreuzberger2023]:

- **Trôi dữ liệu và trôi khái niệm:** phân bố đầu vào, tỉ lệ bệnh, giá thị trường thay đổi theo thời gian; cần giám sát (PSI, phân bố xác suất dự báo, hiệu quả khi có nhãn muộn) và huấn luyện lại định kỳ.
- **Thiếu hoặc đổi trường dữ liệu:** như huyết áp, cholesterol vắng mặt năm 2024; API phải chịu được giá trị thiếu (pipeline của chương tự điền và có cờ thiếu) và có mô hình dự phòng.
- **Nhất quán tiền xử lý:** đóng gói tiền xử lý cùng mô hình; kiểm tra lược đồ đầu vào (Pydantic).
- **Hiệu chỉnh và ngưỡng:** xác suất phải đúng nghĩa; ngưỡng phải đặt theo chi phí của bên dùng và được xem lại khi tỉ lệ bệnh đổi.
- **Độ trễ, tài nguyên, mở rộng:** nạp mô hình một lần, xử lý theo lô, nhiều tiến trình; mô hình lớn cần lượng tử hóa hoặc GPU.
- **Phiên bản và tái lập:** mỗi phản hồi ghi `model_version`; lưu dữ liệu, mã, siêu tham số của từng phiên bản để có thể quay lui.
- **Bảo mật, quyền riêng tư, pháp lý:** dữ liệu sức khỏe là dữ liệu nhạy cảm (mã hóa đường truyền, xác thực, không ghi nhật ký thông tin định danh); mô hình y tế cần giải thích được, kiểm tra công bằng giữa các nhóm dân cư, và chỉ đóng vai trò hỗ trợ, không thay chẩn đoán.

:::question 10
Compare classification and regression models in practical applications. Explain the main challenges of deploying a trained Deep Learning model as a real-world web application or API. (So sánh mô hình phân loại và hồi quy trong ứng dụng thực tế; thách thức chính khi triển khai mô hình học sâu thành ứng dụng web hoặc API.)
:::

:::answer
**So sánh trong ứng dụng (Bảng 2.18).** Phân loại (sàng lọc tiểu đường) cho xác suất và nhãn; cần **ngưỡng** gắn với chi phí sai lầm bất đối xứng (bỏ sót nặng hơn báo nhầm) và xác suất phải được hiệu chỉnh; đo bằng AUC {{v:ch2.diab.dep.auc}}, PR-AUC {{v:ch2.diab.dep.pr_auc}}, recall {{v:ch2.diab.dep.recall}}. Hồi quy (định giá nhà) cho một con số; cần đi kèm mức sai số và cập nhật theo thị trường; đo bằng MAE {{v:ch2.house.hgb.mae}}, MAPE {{v:ch2.house.hgb.mape}}. Cùng một thuật toán giải được cả hai; khác biệt nằm ở cách đầu ra được dùng để ra quyết định.

**Triển khai trong đề tài.** Lưu mô hình **cùng** bộ tiền xử lý (`joblib`), viết API FastAPI (`/predict/diabetes`, `/predict/house`) kiểm tra đầu vào bằng Pydantic, nạp mô hình một lần khi khởi động, trả kèm `model_version`. Đo {{v:ch2.lat.n}} yêu cầu qua HTTP: độ trễ trung vị {{v:ch2.lat.diabetes.p50}} ms (tiểu đường) và {{v:ch2.lat.house.p50}} ms (giá nhà), phần lớn là tiền xử lý một dòng chứ không phải mô hình; yêu cầu sai bị từ chối với mã {{v:ch2.api.invalid_code}} (Bảng 2.19).

**Thách thức chính:**

1. **Trôi dữ liệu và trôi khái niệm:** với BRFSS, phân bố đặc trưng 2024 so với 2025 gần như không đổi (PSI lớn nhất {{v:ch2.drift.max_psi}}), mô hình đặc trưng chung giữ AUC {{v:ch2.diab.common.auc25}} → {{v:ch2.diab.common.auc24}} (Bảng 2.20); nhưng mô hình giá nhà dự báo thấp khoảng {{v:ch2.house.t.hgb.under}} khi thị trường tăng giá (Bảng 2.8). Cần giám sát liên tục (PSI, phân bố dự báo, sai số khi có nhãn) và huấn luyện lại.
2. **Thiếu/đổi trường dữ liệu:** BRFSS 2024 không có huyết áp, cholesterol; API phải chịu được thiếu dữ liệu, có mô hình dự phòng.
3. **Nhất quán tiền xử lý** giữa huấn luyện và phục vụ.
4. **Hiệu chỉnh xác suất và ngưỡng** (Hình 2.16a), xem lại khi tỉ lệ bệnh đổi.
5. **Độ trễ và mở rộng:** nạp một lần, nhiều tiến trình, theo lô; mô hình lớn cần GPU hoặc nén.
6. **Quản lý phiên bản, tái lập, quay lui.**
7. **Bảo mật, quyền riêng tư, giải thích được, công bằng**; với y tế, mô hình chỉ hỗ trợ sàng lọc, không thay chẩn đoán.
:::

## 2.12. Tiểu kết chương

Chương đã trình bày nền tảng học máy và học sâu qua hai bài toán quy mô lớn. Về hồi quy, trên {{v:ch2.house.n_rows}} căn nhà Hoa Kỳ, đặc trưng vị trí (mã hóa mục tiêu theo mã bưu chính) và mô hình cây tăng cường cho MAPE {{v:ch2.house.hgb.mape}}, R² trên log giá {{v:ch2.house.hgb.r2}}, tốt hơn hồi quy tuyến tính và MLP; kiểm định theo thời gian cho thấy mô hình định giá thấp có hệ thống khi thị trường tăng nhanh. Về phân loại, trên CDC BRFSS 2025, mô hình tốt nhất đạt AUC {{v:ch2.diab.dep.auc}} và giữ khả năng xếp hạng khi chấm trên BRFSS 2024; thực nghiệm minh họa rõ vì sao accuracy đánh lừa trên dữ liệu mất cân bằng và vì sao phải chọn ngưỡng trên validation. Mạng sáu lớp, viết dưới dạng hợp các hàm, được cài bằng NumPy (kiểm chứng bằng gradient số), Keras và PyTorch với kết quả tương đương trên ba bộ dữ liệu; các thí nghiệm nhỏ minh họa hàm mất mát, biến thể gradient descent, tốc độ học, quá khớp và chính quy hóa. Cuối cùng, mô hình được đóng gói thành API với độ trễ trung vị dưới 0,1 giây trên CPU và các thách thức triển khai được định lượng bằng kiểm định theo thời gian trên cả hai bài toán. Các chương sau mở rộng nền tảng này sang dữ liệu ảnh (CNN, Chương 3), chuỗi thời gian (RNN, LSTM, Chương 4) và tri thức có cấu trúc (Chương 5).
