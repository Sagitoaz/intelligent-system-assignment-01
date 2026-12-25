# CHƯƠNG 2. DỮ LIỆU VÀ MÔ HÌNH HỌC SÂU DỰ ĐOÁN NGUY CƠ TIỂU ĐƯỜNG

Chương này trình bày "bộ não thống kê" của hệ thống: agent **Bác sĩ dữ liệu**, một mạng nơ-ron nhiều lớp (Multi-Layer Perceptron – MLP) ước lượng nguy cơ tiểu đường từ các câu trả lời khảo sát sức khỏe. Mã huấn luyện nằm ở `project01/train/train_dl.py` (PyTorch [@paszke2019]), ánh xạ dữ liệu ở `project01/train/brfss.py`, suy luận khi chạy ứng dụng ở `project01/mas/dl_agent.py` (NumPy thuần [@harris2020numpy], không cần PyTorch).

## 2.1. Dữ liệu CDC BRFSS 2025

**Behavioral Risk Factor Surveillance System** (BRFSS) là khảo sát sức khỏe qua điện thoại lớn nhất thế giới do CDC thực hiện hằng năm trên người trưởng thành Hoa Kỳ [@cdc_brfss2025]. Đề tài dùng bản **2025**, bản mới nhất tại thời điểm thực hiện, tải từ tệp gốc của CDC và làm sạch bằng `data_sources/brfss.py` thành `data/processed/brfss2025.csv` ({{v:p.dl.raw_rows}} người trả lời hợp lệ). Bản 2024 (`brfss2024.csv`) được giữ riêng để kiểm định theo thời gian.

Nhãn được lấy từ câu hỏi "Bác sĩ đã bao giờ nói bạn bị tiểu đường chưa?" và gộp thành ba lớp: **không tiểu đường** (gồm cả người chỉ bị khi mang thai), **tiền tiểu đường**, **tiểu đường**. Mô hình chỉ dùng các dòng trả lời đủ mọi đặc trưng (phân tích trên ca đầy đủ), còn lại **{{v:p.dl.rows}}** hồ sơ; {{v:p.dl.dropped}} dòng bị loại, chủ yếu do bỏ trống câu thu nhập hoặc cholesterol.

Bảng 2.1. Phân bố ba lớp trong {{v:p.dl.rows}} hồ sơ BRFSS 2025 dùng để học.

| Lớp | Số hồ sơ | Tỉ lệ |
|---|---|---|
| Không tiểu đường | {{v:p.dl.n_none}} | {{v:p.dl.share_none}} |
| Tiền tiểu đường | {{v:p.dl.n_pre}} | {{v:p.dl.share_pre}} |
| Tiểu đường | {{v:p.dl.n_diabetes}} | {{v:p.dl.share_diabetes}} |

Hai đặc điểm của dữ liệu chi phối mọi lựa chọn phía sau. Thứ nhất, dữ liệu **mất cân bằng mạnh**: lớp tiền tiểu đường chỉ chiếm {{v:p.dl.share_pre}}, một mô hình luôn đoán "không tiểu đường" đã đúng {{v:p.dl.always_none}} số ca. Thứ hai, nhãn là **tự khai**: người mắc bệnh nhưng chưa được chẩn đoán bị tính là "không tiểu đường", nên mô hình học quan hệ với *chẩn đoán đã biết* chứ không phải tình trạng sinh học thật.

## 2.2. Đặc trưng đầu vào và tiền xử lý

Mỗi hồ sơ được biểu diễn bằng vectơ **x** gồm {{v:p.dl.n_features}} số thực. Bảng 2.2 liệt kê đặc trưng và cột nguồn. Biểu mẫu web (`project01/mas/data.py`, hàm `to_vector`) mã hóa hồ sơ người dùng **đúng theo cùng quy tắc** với `brfss.py`, nên dữ liệu lúc dùng thật có cùng dạng với dữ liệu lúc học.

Bảng 2.2. {{v:p.dl.n_features}} đặc trưng đầu vào của mô hình và cột tương ứng trong BRFSS 2025.
{{t:p.features}}

So với phiên bản trước của project (bộ BRFSS 2015 đã làm sạch sẵn trên Kaggle/UCI, 21 đặc trưng), năm câu hỏi không có trong tệp BRFSS 2025 đã làm sạch (đã đo cholesterol trong 5 năm, ăn trái cây, ăn rau, có bảo hiểm y tế, ngại đi khám vì chi phí) được **bỏ khỏi mô hình và khỏi biểu mẫu**; câu "bệnh thận" có trong BRFSS 2025 được thêm vào. Riêng câu "đã đo mỡ máu trong 5 năm" vẫn có trên biểu mẫu nhưng chỉ phục vụ luật nhắc tầm soát R9 (Mục 3.3), không đi vào mô hình. Không đặc trưng nào là kết quả xét nghiệm: BRFSS không đo đường huyết hay HbA1c.

Tiền xử lý gồm hai bước. Dữ liệu được chia **80% huấn luyện / 20% kiểm tra** có phân tầng theo nhãn (hạt giống 42), rồi tách tiếp 15% tập huấn luyện làm tập validation ({{v:p.dl.fit_rows}} hồ sơ để học, {{v:p.dl.val_rows}} để chọn epoch và ngưỡng, {{v:p.dl.test_rows}} để kiểm tra). Mỗi đặc trưng được chuẩn hóa z-score bằng trung bình μⱼ và độ lệch chuẩn σⱼ **chỉ tính trên tập huấn luyện**, tránh rò rỉ thông tin từ tập kiểm tra:

$$ z_j = \frac{x_j - \mu_j}{\sigma_j + 10^{-6}} $$ (2.1)

## 2.3. Kiến trúc MLP và huấn luyện

Mô hình là MLP ba lớp ẩn {{v:p.dl.n_features}} → 128 → 64 → 32 → 3 với {{v:p.dl.n_params}} tham số (Hình 2.1). Mỗi lớp ẩn tính h⁽ˡ⁾ = ReLU(W⁽ˡ⁾·h⁽ˡ⁻¹⁾ + b⁽ˡ⁾) [@nair2010]; lớp ra cho ba logit o₁, o₂, o₃ và hàm softmax biến chúng thành xác suất:

$$ p_k = \frac{e^{o_k}}{\sum_{c=1}^{3} e^{o_c}}, \quad k \in \{\text{không},\ \text{tiền},\ \text{tiểu đường}\} $$ (2.2)

![Hình 2.1. Kiến trúc MLP của agent Bác sĩ dữ liệu: 17 đặc trưng chuẩn hóa, ba lớp ẩn ReLU (Dropout ở hai lớp đầu), lớp ra softmax ba lớp.](../../../figures/project01/mlp.png){w=15.5}

Hàm mất mát là cross-entropy có trọng số lớp, để lỗi trên lớp hiếm bị phạt nặng hơn:

$$ \mathcal{L} = -\frac{1}{N}\sum_{i=1}^{N} w_{y_i} \log p_{y_i}(\mathbf{x}_i), \qquad w_k = \left(\frac{N}{3 N_k}\right)^{0{,}75} $$ (2.3)

trong đó Nₖ là số mẫu lớp k; số mũ 0,75 là mức cân bằng một phần (mũ 1 sẽ cân bằng hoàn toàn và làm độ chính xác tổng giảm mạnh). Tối ưu bằng Adam [@kingma2015adam] với tốc độ học 2·10⁻³, weight decay 10⁻⁵, lô 1.024 mẫu, Dropout 0,15 và 0,1 [@srivastava2014], tối đa {{v:p.dl.epochs}} epoch. Sau mỗi epoch, AUC trên validation được đo và trọng số của epoch tốt nhất được giữ lại (dừng sớm thủ công [@prechelt1998]); epoch được giữ là epoch {{v:p.dl.best_epoch}} (Hình 2.2). Huấn luyện mất khoảng {{v:p.dl.seconds}} giây trên CPU.

![Hình 2.2. Mất mát huấn luyện và chất lượng trên tập validation theo epoch. AUC đạt đỉnh sớm rồi dao động nhẹ, cho thấy dữ liệu lớn nhưng tín hiệu từ các câu hỏi khảo sát có giới hạn.](../../../figures/project01/dl_learning.png){w=15.5}

Vì lớp tiền tiểu đường rất hiếm, nhãn dự đoán không lấy bằng argmax thuần mà bằng argmax của xác suất đã nhân hệ số s = (1; s_tiền; s_TĐ) chọn trên validation để cực đại macro-F1:

$$ \hat{y} = \arg\max_k \, s_k \, p_k $$ (2.4)

Hệ số chọn được là s_tiền = {{v:p.dl.scale_pre}} và s_TĐ = {{v:p.dl.scale_dia}}. Ngoài nhãn, agent tính **chỉ số nguy cơ** liên tục dùng cho các agent khác:

$$ r = p_{\text{TĐ}} + 0{,}5 \, p_{\text{tiền}} $$ (2.5)

Coordinator chia r thành ba mức: dưới 0,10 là *thấp*, dưới 0,25 là *trung bình*, còn lại là *cao*. Sau khi huấn luyện, trọng số được xuất sang tệp `project01/artifacts/dl_model.npz` cùng μ, σ, s; mã kiểm tra bản suy luận NumPy cho xác suất trùng PyTorch với sai số dưới 10⁻⁴.

## 2.4. Kết quả trên tập kiểm tra

Bảng 2.3 so sánh MLP với hai baseline trên cùng tập kiểm tra {{v:p.dl.test_rows}} hồ sơ.

Bảng 2.3. Kết quả trên tập kiểm tra BRFSS 2025 (20% dữ liệu, mô hình chưa từng thấy).
{{t:p.dl_results}}

Bảng 2.4. Chất lượng từng lớp của mô hình đang triển khai.
{{t:p.per_class}}

![Hình 2.3. Ma trận nhầm lẫn trên tập kiểm tra (số ca và tỉ lệ theo hàng). Phần lớn ca tiền tiểu đường bị xếp vào "không tiểu đường" hoặc "tiểu đường".](../../../figures/project01/dl_confusion.png){w=10}

Ba nhận xét chính. (1) MLP có AUC {{v:p.dl.auc}}, cao hơn hồi quy logistic cân bằng lớp ({{v:p.dl.lr_auc}}), nghĩa là xếp hạng nguy cơ tốt hơn mô hình tuyến tính; khoảng cách không lớn vì dữ liệu dạng bảng với ít đặc trưng là vùng mà mô hình tuyến tính và cây quyết định thường rất cạnh tranh [@grinsztajn2022]. (2) Accuracy {{v:p.dl.acc}} **thấp hơn** baseline "luôn đoán không" ({{v:p.dl.always_none}}): đây là cái giá có chủ đích để phát hiện được người bệnh, vì baseline ấy có recall bằng 0 ở hai lớp bệnh. (3) Lớp tiền tiểu đường là điểm yếu lớn nhất: recall chỉ {{v:p.dl.recall_pre}}, precision {{v:p.dl.prec_pre}}. Hai câu hỏi khảo sát không phân biệt được người có đường huyết hơi cao với người bình thường; đây là giới hạn của dữ liệu chứ không chỉ của mô hình.

Độ quan trọng hoán vị (xáo trộn một cột, đo AUC giảm) cho thấy mô hình dựa nhiều nhất vào {{v:p.dl.top3}} (Hình 2.4), phù hợp với các yếu tố nguy cơ đã biết của tiểu đường típ 2. Đây là mô tả hành vi của mô hình, không phải quan hệ nhân quả.

![Hình 2.4. Độ quan trọng hoán vị của 17 đặc trưng (mức giảm AUC khi xáo trộn cột trên 6.000 hồ sơ kiểm tra).](../../../figures/project01/dl_importance.png){w=12}

**So sánh bằng biểu đồ.** Hình 2.5 vẽ lại Bảng 2.3 thành cột. MLP đang dùng đứng đầu về AUC ({{v:p.dl.auc}}) và macro-F1 ({{v:p.dl.f1}}), nhưng không đứng đầu ở mọi cột. Hồi quy logistic tìm ra nhiều người bệnh hơn (recall tiểu đường {{v:p.cmp.lr_recall_dia}}, tiền tiểu đường {{v:p.cmp.lr_recall_pre}}), đổi lại nó báo nhầm nhiều hơn nên accuracy chỉ còn {{v:p.dl.lr_acc}}. Accuracy và recall thay đổi theo cách đặt ngưỡng, còn AUC thì không, nên AUC là thước đo chính để chọn mô hình.

![Hình 2.5. So sánh các mô hình đoán nguy cơ trên cùng tập kiểm tra BRFSS 2025 (số liệu của Bảng 2.3).](../../../figures/project01/compare_risk.png){w=15.5}

**Ba mô hình học sâu của project.** Ngoài MLP dùng trong buổi hội chẩn, tab Xét nghiệm dùng lại hai mô hình của tiểu luận: LSTM sáu lớp dự báo đường huyết sau 30 phút (dữ liệu CGMacros, 45 người) và ResNet-18 chấm mức bệnh võng mạc từ ảnh đáy mắt (RetinaMNIST, 1.600 ảnh). Ba mô hình giải ba bài toán khác nhau, dùng thước đo khác nhau, nên không so trực tiếp với nhau; Hình 2.6 so mỗi mô hình với mốc của chính bài toán đó. MLP hơn hồi quy logistic {{v:p.cmp.mlp_gain}} AUC. LSTM có sai số thấp hơn hồi quy Ridge {{v:p.cmp.lstm_vs_ridge}} và thấp hơn cách giữ nguyên số đo cuối {{v:p.cmp.lstm_vs_last}}. ResNet-18 học chuyển giao có AUC trung bình cao nhất, nhưng mức hơn CNN nhỏ ({{v:p.cmp.eye_gain}}) chỉ xấp xỉ độ lệch chuẩn giữa các lần chạy ({{v:p.cmp.eye_std}}), và accuracy trung bình không cao hơn ({{v:p.cmp.eye_acc}} so với {{v:p.cmp.eye_acc_cnn}}).

![Hình 2.6. Mỗi mô hình học sâu (cột xanh) so với các mốc của cùng bài toán (cột xám). Ở ô ảnh đáy mắt, cột là trung bình ba lần chạy và vạch là độ lệch chuẩn; riêng ResNet-18 học từ đầu chỉ chạy một lần.](../../../figures/project01/compare_tasks.png){w=15.5}

**Kiểm định theo thời gian.** BRFSS 2024 không hỏi huyết áp cao và cholesterol cao (hai câu chỉ hỏi vào năm lẻ), nên kiểm định dùng một biến thể 15 đặc trưng học trên cùng tập huấn luyện 2025. Bảng 2.5 cho thấy AUC trên toàn bộ {{v:p.dl.t_rows24}} hồ sơ đầy đủ của năm 2024 không giảm so với tập kiểm tra 2025: quan hệ mô hình học được ổn định giữa hai năm khảo sát liền nhau.

Bảng 2.5. Kiểm định theo thời gian: học trên BRFSS 2025, đánh giá trên BRFSS 2024.
{{t:p.temporal}}

Bảng 2.6 đối chiếu với phiên bản trước của project. Số liệu hai phiên bản không so trực tiếp được (khác năm, khác đặc trưng, khác cách làm sạch); điểm đáng kể là phiên bản hiện tại dùng dữ liệu mới hơn mười năm, tự làm sạch từ nguồn gốc và có kiểm định trên năm khác.

Bảng 2.6. Phiên bản mô hình trước và hiện tại.
{{t:p.old_new}}

:::question 39
Explain your diabetes prediction application. What dataset did you use? What are the input features, target variable, Deep Learning architecture, and prediction output? (Giải thích ứng dụng dự đoán tiểu đường: dữ liệu, đặc trưng đầu vào, biến mục tiêu, kiến trúc học sâu và đầu ra dự đoán.)
:::

:::answer
**Trả lời ngắn.** Ứng dụng là agent "Bác sĩ dữ liệu" trong Phòng khám AI: một MLP học từ khảo sát CDC BRFSS 2025 để ước lượng xác suất một người thuộc ba lớp không tiểu đường, tiền tiểu đường, tiểu đường.

**Dữ liệu.** Tệp gốc BRFSS 2025 của CDC, làm sạch còn {{v:p.dl.raw_rows}} người trả lời; giữ {{v:p.dl.rows}} hồ sơ đủ thông tin, chia 80/20 có phân tầng; kiểm định thêm trên BRFSS 2024 ({{v:p.dl.t_rows24}} hồ sơ).

**Đầu vào.** {{v:p.dl.n_features}} đặc trưng khảo sát (Bảng 2.2): huyết áp cao, mỡ máu cao, BMI, hút thuốc, đột quỵ, bệnh tim, bệnh thận, vận động, rượu bia, sức khỏe tự đánh giá, số ngày tinh thần/thể chất kém, khó đi lại, giới, nhóm tuổi, học vấn, thu nhập; chuẩn hóa z-score theo công thức (2.1). Không có kết quả xét nghiệm.

**Mục tiêu.** Nhãn ba lớp từ câu "bác sĩ đã nói bạn bị tiểu đường chưa" (tự khai), mất cân bằng: tiền tiểu đường {{v:p.dl.share_pre}}, tiểu đường {{v:p.dl.share_diabetes}}.

**Kiến trúc.** MLP {{v:p.dl.n_features}} → 128 → 64 → 32 → 3, ReLU, Dropout, softmax ({{v:p.dl.n_params}} tham số), cross-entropy có trọng số lớp (2.3), Adam, giữ epoch có AUC validation cao nhất.

**Đầu ra.** Ba xác suất, nhãn theo argmax có hệ số (2.4), chỉ số nguy cơ r = p_TĐ + 0,5·p_tiền (2.5) quy ra mức thấp/trung bình/cao, cùng danh sách yếu tố đẩy nguy cơ lên và phép thử "nếu thay đổi thói quen thì nguy cơ giảm bao nhiêu".

**Chất lượng.** Trên tập kiểm tra: AUC {{v:p.dl.auc}}, macro-F1 {{v:p.dl.f1}}, accuracy {{v:p.dl.acc}}; recall tiểu đường {{v:p.dl.recall_diabetes}}, tiền tiểu đường chỉ {{v:p.dl.recall_pre}} (Bảng 2.3, 2.4). Vì vậy kết quả chỉ là nguy cơ tham khảo; chẩn đoán phải dựa trên xét nghiệm A1C hoặc đường huyết lúc đói và bác sĩ.
:::

## 2.5. Một hồ sơ mới đi qua mô hình

Mục này lần theo một hồ sơ cụ thể, hồ sơ mẫu "{{v:p.tr.name}}" ({{v:p.tr.age}} tuổi, BMI {{v:p.tr.bmi}}, huyết áp cao, mỡ máu cao, hút thuốc, ít vận động), qua đúng mã đang chạy trong ứng dụng.

1. **Nhập và kiểm tra.** Trình duyệt gửi hồ sơ dạng JSON tới `POST /api/consult`. Hàm `normalize()` chỉ nhận các khóa hợp lệ, ép kiểu và kẹp miền giá trị (tuổi 18–95, chiều cao 130–210 cm, cân nặng 35–180 kg...).
2. **Mã hóa.** `to_vector()` tính BMI = cân nặng / chiều cao², đổi tuổi sang nhóm tuổi BRFSS (ở đây nhóm {{v:p.tr.age_code}}), đổi các câu có/không thành 0/1, tạo vectơ {{v:p.dl.n_features}} số (Bảng 2.7).
3. **Chuẩn hóa.** Áp công thức (2.1) với μ, σ lưu trong `dl_model.npz`; ví dụ BMI {{v:p.tr.bmi}} thành z = {{v:p.tr.z_bmi}}, tức cao hơn trung bình dân số khảo sát.
4. **Lan truyền xuôi.** Nhân ma trận qua ba lớp ẩn; số nơ-ron dương sau ReLU ở ba lớp lần lượt là {{v:p.tr.active}}. Lớp ra cho ba logit ({{v:p.tr.logits}}).
5. **Softmax.** Xác suất: không tiểu đường {{v:p.tr.p_none}}, tiền tiểu đường {{v:p.tr.p_pre}}, tiểu đường {{v:p.tr.p_diabetes}}. Nhân hệ số (2.4) được ({{v:p.tr.scaled}}), nhãn là **{{v:p.tr.label}}**; chỉ số nguy cơ (2.5) r = {{v:p.tr.index}}, thuộc mức *cao*.
6. **Giải thích.** Agent thay từng đặc trưng bằng giá trị trung bình dân số rồi chạy lại mô hình để đo mức đóng góp: yếu tố đẩy nguy cơ lên nhiều nhất là {{v:p.tr.drivers}}. Phép thử what-if đặt từng thói quen về mức lành mạnh; thay đổi có lợi nhất theo mô hình là {{v:p.tr.whatif}}.
7. **Trả về.** Kết quả được đóng gói thành một lượt nói của Bác sĩ dữ liệu trong kịch bản hội chẩn (Chương 3) rồi gửi về trình duyệt dưới dạng JSON.

Bảng 2.7. Vectơ đầu vào của hồ sơ mẫu trước và sau chuẩn hóa (tính bởi mô hình đang triển khai).
{{t:p.tr.vector}}

:::question 42
Demonstrate how a new input sample is processed by one of your deployed Deep Learning applications. Trace the process from user input to prediction output. (Minh họa cách một mẫu mới được xử lý bởi ứng dụng học sâu đã triển khai, từ dữ liệu người dùng nhập tới kết quả dự đoán.)
:::

:::answer
**Trả lời ngắn.** Hồ sơ đi qua bảy bước: nhập → kiểm tra → mã hóa thành vectơ {{v:p.dl.n_features}} số → chuẩn hóa → lan truyền xuôi qua MLP → softmax và quy tắc quyết định → giải thích và trả JSON.

**Lần theo hồ sơ mẫu "{{v:p.tr.name}}"** ({{v:p.tr.age}} tuổi, BMI {{v:p.tr.bmi}}, huyết áp cao, mỡ máu cao, hút thuốc, ít vận động), chạy bằng chính mô hình trong `dl_model.npz`:

1. Giao diện gửi `POST /api/consult {profile}`; `normalize()` loại khóa lạ, kẹp giá trị ngoài miền.
2. `to_vector()` tính BMI, đổi tuổi sang nhóm BRFSS {{v:p.tr.age_code}}, có/không thành 1/0 (Bảng 2.7).
3. Chuẩn hóa zⱼ = (xⱼ − μⱼ)/σⱼ bằng thống kê của tập huấn luyện: BMI thành z = {{v:p.tr.z_bmi}}.
4. Lan truyền xuôi h = ReLU(W·h + b) qua 128, 64, 32 nơ-ron (số nơ-ron dương: {{v:p.tr.active}}); lớp ra cho ba logit {{v:p.tr.logits}}.
5. Softmax: không {{v:p.tr.p_none}}, tiền {{v:p.tr.p_pre}}, tiểu đường {{v:p.tr.p_diabetes}}; nhãn theo argmax có hệ số là **{{v:p.tr.label}}**; chỉ số nguy cơ r = p_TĐ + 0,5·p_tiền = {{v:p.tr.index}} → mức *cao*.
6. Giải thích bằng cách thay từng đặc trưng về trung bình dân số: {{v:p.tr.drivers}}; what-if tốt nhất: {{v:p.tr.whatif}}.
7. Kết quả thành sự kiện "Bác sĩ dữ liệu" trong kịch bản hội chẩn; luật an toàn và bác sĩ phản biện dùng tiếp r để quyết định mức cuối (Mục 3.4).

Toàn bộ bước 2–6 mất khoảng {{v:p.lat.predictor.p50}} ms (trung vị, Bảng 6.3). Kết quả là nguy cơ tham khảo theo dân số khảo sát, không phải chẩn đoán.
:::

## 2.6. So sánh với ứng dụng dự báo giá cổ phiếu và giá nhà

Trong quá trình học môn, ngoài ứng dụng tiểu đường còn hai ứng dụng dự báo khác được xây dựng trong cùng kho mã: **dự báo giá cổ phiếu** bằng mạng hồi quy (Chương 4 của tiểu luận, `tieuluan/ch4_rnn/`, ứng dụng minh họa Streamlit ở `deployment/tieuluan/`) và **dự đoán giá nhà** (Chương 2 của tiểu luận, `tieuluan/ch2_ml/` với API FastAPI `tieuluan/ch2_ml/api.py` [@fastapi2026]; phiên bản đầu ở Assignment 02 gồm backend FastAPI `backend/` và giao diện React `web/`). Bảng 2.8 đặt ba ứng dụng cạnh nhau.

Bảng 2.8. So sánh ba ứng dụng dự đoán trong kho mã (số liệu đọc từ kết quả đã lưu của từng ứng dụng).
{{t:p.compare}}

Khác biệt cốt lõi nằm ở **cấu trúc dữ liệu**. Hồ sơ sức khỏe và căn nhà là các dòng độc lập, thứ tự không mang thông tin, nên mô hình nhận một vectơ cố định (MLP, cây tăng cường). Giá cổ phiếu là chuỗi thời gian: giá trị hôm nay phụ thuộc các phiên trước, nên dùng RNN/LSTM/GRU [@hochreiter1997; @cho2014] với cửa sổ trượt và **phải chia kiểm tra theo thời gian**, không được xáo trộn như hai bài toán còn lại. Kéo theo đó là khác biệt về **thước đo**: phân loại mất cân bằng cần recall từng lớp, AUC, hiệu chuẩn; hồi quy giá nhà dùng MAE, RMSE, MAPE theo đơn vị tiền; dự báo lợi suất phải so với baseline ngây thơ "lợi suất bằng 0" và kiểm định ý nghĩa thống kê, vì thị trường gần hiệu quả khiến baseline rất khó vượt [@fama1970]. Kết quả Chương 4 minh họa đúng điều này: mô hình tốt nhất ({{v:p.cmp.stock_best}}) có RMSE {{v:p.cmp.stock_rmse}}% so với {{v:p.cmp.stock_naive}}% của baseline (p = {{v:p.cmp.stock_p}}), và đoán hướng đúng {{v:p.cmp.stock_dir}} so với {{v:p.cmp.stock_major}} của lớp đa số.

:::question 41
Compare your diabetes prediction application with your stock price prediction and house price prediction applications. Explain the differences in input data, prediction objectives, model outputs, and evaluation metrics. (So sánh ứng dụng dự đoán tiểu đường với ứng dụng dự báo giá cổ phiếu và giá nhà: khác biệt về dữ liệu vào, mục tiêu, đầu ra và thước đo đánh giá.)
:::

:::answer
**Trả lời ngắn.** Ba ứng dụng khác nhau trước hết ở dạng dữ liệu: hồ sơ sức khỏe và căn nhà là các dòng độc lập (dữ liệu bảng), còn giá cổ phiếu là chuỗi thời gian có thứ tự. Từ đó kéo theo khác biệt về mô hình, đầu ra, cách chia kiểm tra và thước đo (Bảng 2.8).

**Dữ liệu vào.** Tiểu đường: {{v:p.dl.n_features}} câu trả lời khảo sát BRFSS 2025 của {{v:p.dl.rows}} người (nhị phân, thứ bậc, số). Giá nhà: đặc điểm căn nhà (diện tích, số phòng, vị trí), {{v:p.cmp.house_rows}} tin đăng, nhiều biến phân loại. Cổ phiếu: cửa sổ các phiên giá trước của {{v:p.cmp.stock_n}} mã; thứ tự thời gian là thông tin chính.

**Mục tiêu và đầu ra.** Tiểu đường là phân loại ba lớp, đầu ra là ba xác suất cộng chỉ số nguy cơ và giải thích, được các agent khác dùng tiếp. Giá nhà là hồi quy, đầu ra một số tiền. Cổ phiếu là hồi quy lợi suất ngày kế tiếp (một số) và phân loại hướng tăng/giảm (một xác suất).

**Thước đo.** Tiểu đường: AUC {{v:p.dl.auc}}, macro-F1 {{v:p.dl.f1}}, recall từng lớp (tiền tiểu đường {{v:p.dl.recall_pre}}), vì accuracy bị lớp đa số làm sai lệch. Giá nhà: MAE {{v:p.cmp.house_mae}} USD, MAPE {{v:p.cmp.house_mape}} (sai số theo đơn vị tiền và phần trăm). Cổ phiếu: RMSE so với baseline "lợi suất 0" ({{v:p.cmp.stock_rmse}}% so với {{v:p.cmp.stock_naive}}%) và độ chính xác hướng so với lớp đa số ({{v:p.cmp.stock_dir}} so với {{v:p.cmp.stock_major}}), kèm kiểm định ý nghĩa.

**Cách kiểm tra.** Tiểu đường và giá nhà chia ngẫu nhiên có giữ lại tập kiểm tra (tiểu đường thêm kiểm định trên BRFSS 2024); cổ phiếu bắt buộc chia theo thời gian để không dùng tương lai dự báo quá khứ.

**Kết luận.** Hai bài toán bảng cho dự đoán tốt hơn baseline nhưng sai số còn đáng kể (MAPE giá nhà {{v:p.cmp.house_mape}}; recall tiền tiểu đường {{v:p.dl.recall_pre}}); bài toán cổ phiếu gần như không vượt baseline, phù hợp giả thuyết thị trường hiệu quả. Riêng ứng dụng tiểu đường là quyết định liên quan sức khỏe nên phải có luật an toàn và lời khuyên gặp bác sĩ đi kèm.
:::

## 2.7. So sánh các mô hình học sâu của project

Project dùng sáu mô hình học sâu: ba mô hình tự huấn luyện (MLP, LSTM, ResNet-18) và ba mô hình Transformer có sẵn (MiniLM, envit5, Qwen2.5-1.5B). Bảng 2.9 đặt chúng cạnh nhau. Số lớp chỉ đếm lớp có tham số. Với Transformer, con số là số khối; mỗi khối lại gồm nhiều lớp nhỏ, nên không so ngang với ba mạng đầu.

Bảng 2.9. Sáu mô hình học sâu của project: số lớp, số tham số, nhiệm vụ và kết quả.
{{t:p.models}}

![Hình 2.7. Số lớp và số tham số của sáu mô hình học sâu. Trục số tham số theo thang log.](../../../figures/project01/compare_size.png){w=15.5}

Số lớp và số tham số không đi cùng nhau: LSTM có 6 lớp, MiniLM có 6 khối, nhưng MiniLM nhiều tham số gấp khoảng {{v:p.depth.times}} lần (Hình 2.7). Các mô hình làm việc khác nhau, nên cột kết quả chỉ so mỗi mô hình với mốc của chính nó, không xếp hạng sáu mô hình với nhau.

**Thêm lớp có giúp không?** MLP và LSTM được huấn luyện lại với số lớp khác nhau, giữ nguyên dữ liệu, số epoch và cách huấn luyện, mỗi cấu hình ba lần (Bảng 2.10, Hình 2.8). Số trong Bảng 2.10 là trung bình ba lần chạy nên lệch nhẹ so với mô hình đang triển khai ở Bảng 2.9, vốn là một lần chạy.

Bảng 2.10. Kết quả khi thay đổi số lớp (trung bình ± độ lệch chuẩn của ba lần chạy; AUC cao hơn là tốt hơn, RMSE thấp hơn là tốt hơn, đơn vị mg/dL).
{{t:p.depth}}

![Hình 2.8. Kết quả theo số lớp; vạch đứng là độ lệch chuẩn qua ba lần chạy. Trục tung được phóng to nên khoảng cách trông lớn hơn thực tế. ResNet-18 học từ đầu chỉ chạy một lần.](../../../figures/project01/compare_depth.png){w=15.5}

- **MLP.** Từ 1 lên 3 lớp, AUC tăng từ {{v:p.depth.mlp1}} lên {{v:p.depth.mlp3}}. Từ 3 đến 6 lớp, kết quả gần như bằng nhau. Với 9 lớp, AUC trung bình giảm còn {{v:p.depth.mlp9}} và dao động mạnh hơn giữa các lần chạy.
- **LSTM.** Mạng 4, 5 và 6 lớp có sai số gần như nhau ({{v:p.depth.lstm4}}; {{v:p.depth.lstm5}}; {{v:p.depth.lstm6}} mg/dL). Mạng 7 lớp kém hơn ({{v:p.depth.lstm7}} mg/dL).
- **Mạng xem ảnh.** Khi cùng học từ đầu, 18 lớp ({{v:p.depth.eye18}}) hầu như không hơn 7 lớp ({{v:p.depth.eye7}}). Mức tăng lên {{v:p.depth.eye18t}} đến từ học chuyển giao, và còn dao động nhiều (độ lệch chuẩn {{v:p.depth.eye18t_std}}).

Như vậy số lớp đang dùng (MLP 4 lớp, LSTM 6 lớp) nằm trong vùng cho kết quả tốt, nhưng không phải lựa chọn tốt nhất duy nhất: mạng ít lớp hơn cho kết quả tương đương. Giới hạn của phép đo là số epoch được giữ cố định, trong khi mạng sâu hơn có thể cần huấn luyện lâu hơn.
