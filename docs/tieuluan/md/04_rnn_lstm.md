# CHƯƠNG 4. MẠNG NƠ-RON HỒI QUY RNN VÀ LSTM

## 4.1. Dữ liệu chuỗi và bài toán dự báo chuỗi thời gian

### 4.1.1. Vì sao thứ tự quan trọng

Dữ liệu chuỗi (sequential data) là dữ liệu mà **thứ tự** của các phần tử mang thông tin: các phiên giao dịch của một cổ phiếu, các lần đo đường huyết trong ngày, các từ trong một câu, các khung hình của một đoạn video. Hai chuỗi lợi suất +1%, +1%, −1%, −1% và +1%, −1%, +1%, −1% có cùng trung bình và cùng độ lệch chuẩn, nhưng kể hai câu chuyện khác nhau: một bên là hai phiên tăng nối tiếp rồi đảo chiều, bên kia là giá giằng co luân phiên. Một mạng truyền thẳng (MLP) ở Chương 2 nhận đầu vào như một vector có độ dài cố định và coi mỗi ô là một đặc trưng riêng; muốn nó "hiểu" thứ tự thì phải tự thiết kế đặc trưng. Mạng tích chập (CNN) ở Chương 3 khai thác được tính cục bộ nhưng chỉ nhìn trong một cửa sổ có độ rộng cố định.

Ký hiệu một chuỗi đầu vào là x₁, x₂, …, x_T, trong đó mỗi xₜ ∈ ℝᵈ là vector d đặc trưng tại bước t. Với chuỗi thời gian tài chính, bài toán **dự báo một bước** (one-step-ahead forecasting) là ước lượng đại lượng yₜ₊₁ (lợi suất hay hướng của phiên kế tiếp) chỉ từ thông tin đến hết bước t:

$$ \hat{y}_{t+1} = F(x_{t-L+1}, \ldots, x_t), $$ (4.1)

với L là **độ dài cửa sổ** (số phiên quá khứ được nhìn). Ràng buộc "chỉ dùng thông tin đến hết bước t" là ranh giới giữa một mô hình dự báo thật và một mô hình vô tình nhìn thấy tương lai; mục 4.7 trình bày cách chương giữ ràng buộc này.

### 4.1.2. Ba đặc điểm của chuỗi giá cổ phiếu

Chuỗi giá cổ phiếu khác các chuỗi "dễ" như nhiệt độ hay điện năng tiêu thụ ở ba điểm, quyết định cách xây dựng và đánh giá mô hình trong chương:

- **Phi dừng (non-stationary).** Mức giá trôi theo thời gian: S&P 500 tăng từ khoảng 2.000 điểm năm 2015 lên khoảng {{v:ch4.price_level}} điểm trung bình trong giai đoạn kiểm tra. Lợi suất logarit rₜ = ln(Pₜ/Pₜ₋₁) ổn định hơn nhiều nên là đại lượng được mô hình hóa; nhưng ngay cả lợi suất cũng có **biến động thay đổi theo thời gian**: độ lệch chuẩn lợi suất ngày là {{v:ch4.train_sd}}% trong giai đoạn huấn luyện, {{v:ch4.val_sd}}% trong 2023–2024 và {{v:ch4.test_sd}}% trong 2025–2026.
- **Tỉ lệ tín hiệu trên nhiễu cực thấp.** Theo giả thuyết thị trường hiệu quả, thông tin công khai trong giá quá khứ đã được phản ánh vào giá hiện tại [@fama1970], nên phần dự báo được của lợi suất ngày (nếu có) rất nhỏ so với phần ngẫu nhiên.
- **Đuôi béo và cú sốc.** Phiên 04/04/2025, S&P 500 giảm {{v:ch4.shock_ret}}% (log) sau thông báo thuế quan, rồi ngày 09/04/2025 tăng {{v:ch4.rebound_ret}}%; những phiên như vậy chi phối sai số bình phương.

Chương này dùng dữ liệu cổ phiếu làm bài toán xuyên suốt: từ mạng hồi quy đơn giản (mục 4.2), vấn đề gradient (mục 4.3), LSTM và GRU (mục 4.4–4.5), so sánh với CNN và Transformer (mục 4.6), đến thực nghiệm trên 19 mã cổ phiếu đến phiên 04/12/2026 (mục 4.7–4.9).

### 4.1.3. Ba bộ chuỗi thời gian của chương

Giá cổ phiếu là chuỗi rất khó. Để thấy LSTM làm được gì khi chuỗi **có** quy luật, chương dùng thêm hai bộ dữ liệu: đường huyết đo liên tục và bụi mịn PM2.5 ở Hà Nội.

Bảng 4.1. Ba bộ chuỗi thời gian của Chương 4.
| Bộ dữ liệu | Liên kết | Kích cỡ | Đầu vào → đầu ra | Cách chia train / val / test |
|---|---|---|---|---|
| CGMacros [@cgmacros2025] | [physionet.org](https://physionet.org/content/cgmacros/1.0.0/) | {{v:d4.cgm_people}} người, {{v:d4.cgm_n}} lần đo, mỗi 15 phút | 2 giờ vừa qua → đường huyết sau 30 phút | theo người: {{v:deep.cgm.n_train}} / {{v:deep.cgm.n_val}} / {{v:deep.cgm.n_test}} mẫu |
| PM2.5 Hà Nội [@openmeteo2026air] | [open-meteo.com](https://open-meteo.com/en/docs/air-quality-api) | {{v:d4.pm_n}} giờ, 08/2022–12/2026 | 24 giờ vừa qua → nồng độ sau 6 giờ | theo thời gian: {{v:deep.pm25.n_train}} / {{v:deep.pm25.n_val}} / {{v:deep.pm25.n_test}} mẫu; test là năm 2026 |
| Giá 19 mã cổ phiếu [@yfinance2026] | [finance.yahoo.com](https://finance.yahoo.com/) | {{v:ch4.n_rows}} dòng, 2015–12/2026 | các phiên vừa qua → lợi suất phiên kế tiếp | theo thời gian; test từ 2025 (mục 4.7) |

Bảng 4.2. Một mẫu của mỗi bộ và mức tự tương quan.
{{t:d4.samples}}

Bảng 4.3. Đường huyết theo nhóm bệnh trong CGMacros.
{{t:d4.groups}}

![Hình 4.1. Hàng trên: một đoạn của mỗi chuỗi. Hàng dưới: phân bố giá trị.](../../../figures/tieuluan/ch4_rnn/ch4_datasets.png){w=16}

**Nhận xét.** Đường huyết của nhóm tiểu đường cao hơn và dao động mạnh hơn hai nhóm còn lại; {{v:d4.cgm_floor}} số lần đo nằm ở mức sàn 40 mg/dL của cảm biến, nên giá trị rất thấp không đáng tin. PM2.5 lệch phải, trung bình {{v:d4.pm_mean}} µg/m³, cao nhất {{v:d4.pm_max}}; {{v:d4.pm_over50}} số ngày có trung bình trên 50 µg/m³. Dữ liệu PM2.5 là ước lượng của mô hình khí quyển CAMS, không phải trạm đo. Khác biệt quan trọng nhất là **tự tương quan**: {{v:d4.cgm_ac}} với đường huyết sau 30 phút, {{v:d4.pm_ac}} với PM2.5 sau 6 giờ, nhưng chỉ {{v:d4.ret_ac}} với lợi suất cổ phiếu. Quá khứ gần nói nhiều về tương lai ở hai chuỗi đầu và gần như không nói gì ở chuỗi thứ ba.

## 4.2. Mạng nơ-ron hồi quy và trạng thái ẩn

### 4.2.1. Công thức

Mạng nơ-ron hồi quy (recurrent neural network, RNN) đọc chuỗi **từng bước một** và mang theo một vector **trạng thái ẩn** (hidden state) hₜ ∈ ℝʰ tóm tắt những gì đã đọc [@elman1990; @rumelhart1986]. Ở mỗi bước, trạng thái mới được tính từ đầu vào mới và trạng thái cũ:

$$ h_t = \tanh\left(W x_t + U h_{t-1} + b\right), \qquad h_0 = 0, $$ (4.2)

$$ \hat{y}_t = V h_t + c. $$ (4.3)

Trong đó W ∈ ℝ^(h×d) là ma trận trọng số đầu vào, U ∈ ℝ^(h×h) là ma trận **hồi quy** nối trạng thái cũ với trạng thái mới, b là vector độ lệch, V và c thuộc lớp đầu ra. Hàm tanh giữ mỗi phần tử trạng thái trong khoảng (−1; 1). Kiến trúc này thường được gọi là **SimpleRNN** (tên lớp trong Keras) hay **Elman RNN**.

Điểm mấu chốt là **chia sẻ tham số theo thời gian**: cùng một bộ (W, U, b) được dùng lại ở mọi bước. Vì vậy số tham số không phụ thuộc độ dài chuỗi: lớp hồi quy có h·d + h² + h tham số (PyTorch dùng hai vector độ lệch nên thêm h). Mô hình SimpleRNN của thực nghiệm (d = 4 đặc trưng, h = 32) có {{v:ch4.rnn_params}} tham số kể cả lớp đầu ra, dù đọc cửa sổ 60 phiên.

Khi "trải" vòng lặp theo thời gian (Hình 4.2), RNN trở thành một mạng truyền thẳng rất sâu, mỗi bước thời gian là một lớp và các lớp dùng chung trọng số. Cách nhìn này giải thích cả cách huấn luyện (mục 4.3) lẫn khó khăn khi chuỗi dài.

![Hình 4.2. RNN ở dạng vòng lặp (trái) và dạng trải theo thời gian (phải). Mũi tên đen: lan truyền xuôi của trạng thái ẩn; mũi tên đỏ đứt: gradient đi ngược khi huấn luyện bằng BPTT.](../../../figures/tieuluan/ch4_rnn/ch4_rnn_unrolled.png){w=16}

### 4.2.2. Thông tin lan truyền qua chuỗi như thế nào

Thay (4.2) vào chính nó cho thấy hₜ là một hàm lồng nhau của **toàn bộ** quá khứ:

$$ h_t = \tanh\left(W x_t + U \tanh\left(W x_{t-1} + U \tanh\left(\cdots\right) + b\right) + b\right). $$ (4.4)

Thông tin của x₁ không bị bỏ đi mà được "trộn" vào h₁, rồi theo h₁ đi vào h₂, cứ thế đến h_T. Mỗi lần đi qua U và tanh, dấu vết của bước cũ bị biến đổi và thường mờ dần. Bảng 4.4 là ví dụ tính tay với trạng thái một chiều (h = d = 1), W = 1, U = 0,5, b = 0.

Bảng 4.4. Lan truyền xuôi của SimpleRNN một chiều (W = 1, U = 0,5, b = 0, h₀ = 0).
| Bước t | xₜ | W·xₜ + U·hₜ₋₁ | hₜ = tanh(·) |
|---|---|---|---|
| 1 | 0,1 | 0,1 + 0,5 × 0 = 0,1 | 0,0997 |
| 2 | −0,2 | −0,2 + 0,5 × 0,0997 = −0,1502 | −0,1490 |
| 3 | 0,3 | 0,3 + 0,5 × (−0,1490) = 0,2255 | 0,2218 |

Trạng thái cuối 0,2218 mang dấu vết của cả ba đầu vào; đảo thứ tự ba giá trị sẽ cho trạng thái khác. Đóng góp của x₁ vào h₃ bị nhân với U hai lần (0,5² = 0,25) cùng hai đạo hàm tanh, nên nhỏ hơn đóng góp của x₃. Đây là trực giác cho cả "trí nhớ" lẫn "sự quên" của RNN.

### 4.2.3. Các dạng kiến trúc hồi quy

Tùy bài toán, đầu ra được lấy ở những bước khác nhau:

- **Nhiều–một (many-to-one):** đọc cả chuỗi, chỉ dùng h_T để dự báo một giá trị. Đây là dạng của thực nghiệm: đọc 60 phiên, dự báo lợi suất hoặc hướng phiên kế tiếp.
- **Nhiều–nhiều (many-to-many):** có đầu ra ở mọi bước, ví dụ gán nhãn từ loại cho từng từ.
- **Chuỗi sang chuỗi (sequence-to-sequence):** một RNN mã hóa chuỗi vào thành vector, một RNN khác giải mã thành chuỗi ra, như dịch máy [@sutskever2014]; cơ chế chú ý (attention) cho bộ giải mã nhìn lại mọi trạng thái của bộ mã hóa [@bahdanau2015] và là tiền thân của Transformer [@vaswani2017].
- **Hai chiều (bidirectional):** một RNN đọc xuôi, một RNN đọc ngược rồi ghép kết quả [@schuster1997]. Rất hiệu quả cho văn bản, nhưng **không được dùng để dự báo tài chính** vì chiều ngược chính là nhìn vào tương lai.
- **Chồng lớp (stacked):** chuỗi trạng thái của lớp dưới là đầu vào của lớp trên.

### 4.2.4. Trạng thái ẩn trên một chuỗi giá thật

Hình 4.3 cho SimpleRNN đã huấn luyện (mục 4.7) đọc 60 phiên S&P 500 từ {{v:ch4.state_first}} đến {{v:ch4.state_last}}. Mỗi cột của bản đồ nhiệt là vector h_t (32 số) sau phiên t. Trong những tuần bình lặng, các đơn vị chỉ dao động nhẹ quanh 0; quanh cú sập ngày {{v:ch4.shock_date}} và cú bật ngày {{v:ch4.rebound_date}}, nhiều đơn vị chuyển hẳn sang ±1 (bão hòa của tanh) rồi đổi dấu chỉ sau một hai phiên. Trạng thái ẩn của SimpleRNN vì vậy phản ứng mạnh với phiên gần nhất nhưng "nhớ" ngắn: hệ số tự tương quan bậc 1 trung bình của các đơn vị chỉ là {{v:ch4.h_rnn_ac1}}. Để kiểm tra rằng hình vẽ đúng công thức (4.2), trạng thái được tính lại bằng tay từng bước từ trọng số đã học và so với lớp `nn.RNN` của PyTorch: sai khác lớn nhất {{v:ch4.trace_gap}}, tức chỉ là sai số làm tròn.

![Hình 4.3. Lợi suất ngày của S&P 500 (trên) và trạng thái ẩn hₜ của SimpleRNN đã huấn luyện qua 60 phiên (dưới; mỗi hàng một đơn vị ẩn, màu đỏ dương, xanh âm).](../../../figures/tieuluan/ch4_rnn/ch4_rnn_hidden.png){w=16}

:::question 15
What is a Recurrent Neural Network (RNN)? Explain its hidden state and how information is propagated through a sequence. (RNN là gì? Giải thích trạng thái ẩn và cách thông tin lan truyền qua chuỗi.)
:::

:::answer
**Định nghĩa.** RNN là mạng nơ-ron xử lý dữ liệu chuỗi bằng cách đọc **từng bước** và dùng lại **cùng một bộ trọng số** ở mọi bước. Khác MLP, RNN có một vòng lặp: đầu ra trạng thái của bước trước là đầu vào của bước sau.

**Trạng thái ẩn.** Tại bước t, RNN tính hₜ = tanh(W xₜ + U hₜ₋₁ + b), với h₀ = 0 (công thức 4.2). Vector hₜ là "bộ nhớ làm việc" có kích thước cố định, tóm tắt mọi đầu vào x₁, …, xₜ đã đọc; đầu ra (nếu cần) là ŷₜ = V hₜ + c. W đưa thông tin mới vào, U quyết định giữ và biến đổi thông tin cũ thế nào, tanh giữ giá trị trong (−1; 1).

**Lan truyền thông tin.** Thay công thức vào chính nó: hₜ = tanh(W xₜ + U tanh(W xₜ₋₁ + U(…))), nên x₁ ảnh hưởng tới h_T qua chuỗi phép nhân với U và tanh lặp lại T − 1 lần (Hình 4.2). Ví dụ một chiều ở Bảng 4.4 (W = 1, U = 0,5): ba đầu vào 0,1; −0,2; 0,3 cho h₃ = 0,2218, và đổi thứ tự sẽ cho kết quả khác; đóng góp của x₁ đã bị nhân với 0,5² nên nhỏ hơn của x₃. Vì dùng chung trọng số, số tham số không phụ thuộc độ dài chuỗi ({{v:ch4.rnn_params}} tham số cho SimpleRNN 32 đơn vị của chương). Khi trải theo thời gian, RNN là một mạng rất sâu dùng chung trọng số, được huấn luyện bằng lan truyền ngược theo thời gian (BPTT, mục 4.3).

**Minh họa trên dữ liệu của chương.** Hình 4.3: SimpleRNN đọc 60 phiên S&P 500 đến 30/04/2025; quanh cú sập {{v:ch4.shock_date}} ({{v:ch4.shock_ret}}%), nhiều đơn vị của hₜ bão hòa về ±1 rồi đổi dấu sau một hai phiên. Tự tương quan bậc 1 của hₜ chỉ {{v:ch4.h_rnn_ac1}} so với {{v:ch4.c_ac1}} của ô nhớ LSTM: trạng thái của SimpleRNN phản ứng nhanh nhưng nhớ ngắn, đó chính là lý do cần LSTM (Câu 16, 17).
:::

## 4.3. Huấn luyện bằng BPTT: tiêu biến và bùng nổ gradient

### 4.3.1. Lan truyền ngược theo thời gian

RNN được huấn luyện bằng **lan truyền ngược theo thời gian** (backpropagation through time, BPTT): trải mạng thành T lớp rồi áp dụng lan truyền ngược như với mạng sâu thông thường [@werbos1990]. Với hàm mất mát L (trong bài many-to-one, L chỉ phụ thuộc h_T), gradient đi ngược từ bước cuối về bước đầu theo quy tắc chuỗi:

$$ \frac{\partial L}{\partial h_{t-1}} = \left(\frac{\partial h_t}{\partial h_{t-1}}\right)^{\top} \frac{\partial L}{\partial h_t}, \qquad \frac{\partial h_t}{\partial h_{t-1}} = \mathrm{diag}\left(1 - h_t^2\right) U. $$ (4.5)

Vì U được dùng ở mọi bước, gradient của nó là **tổng** đóng góp của mọi bước:

$$ \frac{\partial L}{\partial U} = \sum_{t=1}^{T} \mathrm{diag}\left(1 - h_t^2\right) \frac{\partial L}{\partial h_t}\, h_{t-1}^{\top}. $$ (4.6)

Muốn U học được rằng x₁ quan trọng cho kết quả ở bước T, tín hiệu ∂L/∂h₁ phải còn đủ lớn sau khi đi ngược T − 1 bước. Trên thực tế, chuỗi rất dài thường được cắt thành đoạn (truncated BPTT) để tiết kiệm bộ nhớ, chấp nhận không học được phụ thuộc dài hơn độ dài đoạn.

### 4.3.2. Tích Jacobian: nguồn gốc của tiêu biến và bùng nổ

Lặp (4.5) từ bước T về bước t cho:

$$ \frac{\partial h_T}{\partial h_t} = \prod_{k=t+1}^{T} \mathrm{diag}\left(1 - h_k^2\right) U, \qquad \| \partial h_T / \partial h_t \| \leq \left(\gamma\, \sigma_{\max}(U)\right)^{T-t}, $$ (4.7)

trong đó σ_max(U) là giá trị kỳ dị lớn nhất của U và γ ≤ 1 là cận trên của đạo hàm tanh. Gradient từ quá khứ là **tích của T − t ma trận Jacobian**, nên độ lớn của nó thay đổi theo **hàm mũ** của khoảng cách thời gian [@bengio1994; @pascanu2013]:

- Nếu γ·σ_max(U) < 1, tích co về 0 theo cấp số nhân: **tiêu biến gradient** (vanishing gradient). Với hệ số 0,9 mỗi bước, sau 50 bước còn 0,9⁵⁰ ≈ 0,005; sau 100 bước còn 2,7·10⁻⁵. Thêm vào đó, khi tanh bão hòa (|hₖ| gần 1) thì 1 − hₖ² gần 0, tích càng nhỏ.
- Nếu các thừa số có độ lớn lớn hơn 1 (bán kính phổ của U lớn, hàm kích hoạt không bão hòa), tích tăng theo cấp số nhân: **bùng nổ gradient** (exploding gradient). Với hệ số 1,1 mỗi bước, sau 100 bước gradient lớn gấp 1,1¹⁰⁰ ≈ 13.781 lần.

**Vì sao điều này ngăn việc học phụ thuộc dài hạn.** Gradient (4.6) là tổng của nhiều số hạng; số hạng ứng với khoảng cách xa đã bị nhân với tích (4.7). Khi tiêu biến, các số hạng gần (vài bước) áp đảo hoàn toàn, nên mô hình chỉ học được quan hệ ngắn hạn, dù thông tin cần thiết có trong dữ liệu. Khi bùng nổ, một bước cập nhật có thể đẩy trọng số ra xa, làm loss tăng vọt hoặc thành NaN; quá trình học không ổn định.

### 4.3.3. Các cách khắc phục

- **Cắt chuẩn gradient** (gradient clipping) chữa bùng nổ [@pascanu2013]: nếu ‖g‖ vượt ngưỡng c thì co gradient về độ dài c, giữ nguyên hướng,

$$ g \leftarrow g \cdot \min\left(1, \frac{c}{\Vert g \Vert}\right). $$ (4.8)

Ví dụ g = (6; 8), ‖g‖ = 10, c = 5 thì g được co thành (3; 4). Mọi mô hình của chương dùng c = 1.

- **Khởi tạo và hàm kích hoạt hợp lý**: ma trận hồi quy trực giao hoặc gần đơn vị [@saxe2014; @le2015irnn]; khởi tạo độ lệch cổng quên của LSTM bằng 1 [@jozefowicz2015] hoặc theo thang thời gian cần nhớ [@tallec2018chrono].
- **Kiến trúc có cổng (LSTM, GRU)** chữa tiêu biến ở gốc rễ bằng một đường truyền cộng tính mà Jacobian gần với ma trận đơn vị (mục 4.4.4). Đây là giải pháp quan trọng nhất, với điều kiện cổng được khởi tạo thiên về "giữ" (thí nghiệm ở mục 4.3.4).
- **Thay đệ quy bằng cơ chế khác**: tích chập giãn cách (TCN) [@bai2018tcn], attention [@vaswani2017] hay mô hình không gian trạng thái (mục 4.10) rút ngắn đường đi của gradient.

### 4.3.4. Thí nghiệm: nhớ ký hiệu đầu tiên

{{v:ch4.memory_intro}}

Bảng 4.5. Độ chính xác trên 2.000 chuỗi mới theo độ dài T (trung bình 2 hạt giống; đoán bừa đúng 25%).
{{t:ch4.memory}}

![Hình 4.4. Độ chính xác của bài toán nhớ ký hiệu đầu theo độ dài chuỗi. Vạch đứt: mức đoán bừa 25%.](../../../figures/tieuluan/ch4_rnn/ch4_memory_accuracy.png){w=13}

{{v:ch4.memory_discussion}}

![Hình 4.5. Chuẩn trung bình của ∂L/∂hₜ theo bước thời gian (T = {{v:ch4.grad_T}}, thang log): lúc khởi tạo (trái) và sau huấn luyện (phải). Đường dốc xuống về phía bước 1 là tiêu biến; đường dốc lên là bùng nổ.](../../../figures/tieuluan/ch4_rnn/ch4_gradients.png){w=16}

{{v:ch4.gradient_discussion}}

![Hình 4.6. Bùng nổ gradient và tác dụng của cắt chuẩn gradient: RNN ReLU với ma trận hồi quy {{v:ch4.clip_gain}}·I, huấn luyện bằng SGD trên chuỗi T = {{v:ch4.clip_T}}. Trái: loss; phải: chuẩn gradient trước khi cắt (thang log).](../../../figures/tieuluan/ch4_rnn/ch4_clipping.png){w=16}

{{v:ch4.clipping_discussion}}

:::question 16
What are the vanishing gradient and exploding gradient problems in RNNs? Why do these problems affect long-term dependency learning? (Tiêu biến và bùng nổ gradient trong RNN là gì? Vì sao chúng cản trở việc học phụ thuộc dài hạn?)
:::

:::answer
**Nguồn gốc.** RNN được huấn luyện bằng BPTT: gradient từ bước cuối đi ngược qua từng bước, mỗi bước nhân với Jacobian ∂hₖ/∂hₖ₋₁ = diag(1 − hₖ²)·U (công thức 4.5). Vì vậy gradient tới bước t là **tích của T − t ma trận**: ‖∂h_T/∂hₜ‖ ≤ (γ·σ_max(U))^(T−t) (công thức 4.7).

- **Tiêu biến gradient:** các thừa số có độ lớn dưới 1 (σ_max(U) nhỏ, tanh bão hòa) nên tích co về 0 theo hàm mũ; ví dụ 0,9¹⁰⁰ ≈ 2,7·10⁻⁵. Tín hiệu học từ các bước xa gần như bằng 0.
- **Bùng nổ gradient:** các thừa số lớn hơn 1 nên tích tăng theo hàm mũ (1,1¹⁰⁰ ≈ 13.781); một bước cập nhật quá lớn làm loss tăng vọt hoặc thành NaN.

**Vì sao cản trở phụ thuộc dài hạn.** Gradient của U là tổng đóng góp của mọi bước (4.6). Khi tiêu biến, số hạng của các bước gần áp đảo, nên mạng chỉ học được quan hệ vài bước, dù thông tin cần thiết nằm xa hơn; khi bùng nổ, quá trình tối ưu mất ổn định nên không học được gì.

**Bằng chứng thực nghiệm của chương (mục 4.3.4).** {{v:ch4.q16_evidence}}

**Cách khắc phục.** Cắt chuẩn gradient g ← g·min(1, c/‖g‖) chữa bùng nổ; khởi tạo hợp lý giúp giảm nhẹ; kiến trúc có cổng LSTM/GRU chữa tiêu biến nhờ đường truyền cộng tính của ô nhớ (Câu 17); attention, TCN và mô hình không gian trạng thái rút ngắn đường đi của gradient.
:::

## 4.4. Bộ nhớ dài–ngắn hạn LSTM

### 4.4.1. Ý tưởng: một băng chuyền có cổng

LSTM (long short-term memory) do Hochreiter và Schmidhuber đề xuất năm 1997 để giải quyết đúng vấn đề tiêu biến gradient [@hochreiter1997]; cổng quên được Gers và cộng sự bổ sung năm 2000 [@gers2000] và có mặt trong mọi cài đặt hiện nay. LSTM tách bộ nhớ thành hai vector: **ô nhớ** (cell state) cₜ chạy dọc chuỗi như một băng chuyền, chỉ bị sửa bằng phép nhân và phép cộng từng phần tử; và **trạng thái ẩn** hₜ là phần của ô nhớ được đưa ra ngoài. Ba **cổng** (gate) là các lớp sigmoid cho giá trị trong (0; 1), quyết định xóa, ghi và đọc bao nhiêu (Hình 4.7).

![Hình 4.7. Một ô LSTM: băng chuyền ô nhớ cₜ ở trên, bốn khối tính từ [hₜ₋₁, xₜ] ở dưới; × và + là phép nhân, cộng từng phần tử.](../../../figures/tieuluan/ch4_rnn/ch4_lstm_cell.png){w=16}

### 4.4.2. Công thức đầy đủ

Với [hₜ₋₁, xₜ] là phép ghép hai vector, σ là hàm sigmoid và ⊙ là phép nhân từng phần tử:

$$ f_t = \sigma\left(W_f x_t + U_f h_{t-1} + b_f\right) \quad \text{(cổng quên)} $$ (4.9)

$$ i_t = \sigma\left(W_i x_t + U_i h_{t-1} + b_i\right) \quad \text{(cổng vào)} $$ (4.10)

$$ g_t = \tanh\left(W_g x_t + U_g h_{t-1} + b_g\right) \quad \text{(nội dung ứng viên)} $$ (4.11)

$$ o_t = \sigma\left(W_o x_t + U_o h_{t-1} + b_o\right) \quad \text{(cổng ra)} $$ (4.12)

$$ c_t = f_t \odot c_{t-1} + i_t \odot g_t \quad \text{(cập nhật ô nhớ)} $$ (4.13)

$$ h_t = o_t \odot \tanh\left(c_t\right) \quad \text{(trạng thái ẩn)} $$ (4.14)

Bốn khối (4.9)–(4.12) có cùng dạng với SimpleRNN, nên LSTM có số tham số gấp bốn: 4·(h·d + h² + h). Với d = 4, h = 32, lớp LSTM của Keras có 4.736 tham số, cộng lớp ra thành {{v:ch4.keras_params}}; bản PyTorch có thêm một vector độ lệch cho mỗi khối nên là {{v:ch4.lstm_params}}.

### 4.4.3. Vai trò từng thành phần

- **Cổng quên fₜ** quyết định giữ lại bao nhiêu phần của ô nhớ cũ cₜ₋₁: fₜ ≈ 1 là giữ nguyên, fₜ ≈ 0 là xóa.
- **Cổng vào iₜ** quyết định ghi bao nhiêu phần nội dung mới gₜ vào ô nhớ; gₜ (tanh, trong (−1; 1)) là "điều muốn ghi".
- **Ô nhớ cₜ** là bộ nhớ dài hạn: tổng có trọng số của trí nhớ cũ và thông tin mới (4.13). Vì không đi qua hàm nén ở mỗi bước, cₜ có thể giữ một giá trị gần như nguyên vẹn qua hàng trăm bước.
- **Cổng ra oₜ** quyết định phần nào của ô nhớ (sau khi nén bằng tanh) được đưa ra thành hₜ.
- **Trạng thái ẩn hₜ** là bộ nhớ ngắn hạn, "đầu ra làm việc" của ô ở bước t: được dùng để tính các cổng ở bước sau và đưa vào lớp dự báo.

**Ví dụ tính tay.** cₜ₋₁ = 0,8; fₜ = 0,9; iₜ = 0,2; gₜ = −0,5; oₜ = 0,7. Khi đó cₜ = 0,9 × 0,8 + 0,2 × (−0,5) = 0,62 và hₜ = 0,7 × tanh(0,62) ≈ 0,386. Thông tin mới mang dấu âm nhưng không xóa trí nhớ vì cổng quên giữ 90%. Nếu fₜ = 0,1 thì cₜ = 0,08 − 0,1 = −0,02: mô hình gần như quên quá khứ để chạy theo thông tin mới.

### 4.4.4. Vì sao LSTM giảm được tiêu biến gradient

Theo đường trực tiếp trên băng chuyền (4.13), đạo hàm của ô nhớ theo ô nhớ trước đó là:

$$ \frac{\partial c_t}{\partial c_{t-1}} = \mathrm{diag}\left(f_t\right) + (\text{các số hạng gián tiếp qua } h_{t-1}), \qquad \frac{\partial c_T}{\partial c_t} \approx \prod_{k=t+1}^{T} \mathrm{diag}\left(f_k\right). $$ (4.15)

Khác với (4.7), tích này **không chứa ma trận U** và không chứa đạo hàm tanh; mỗi thừa số là một vector cổng mà **mạng tự học**. Khi cần nhớ, mạng đẩy fₖ về gần 1 và gradient đi ngược hàng trăm bước gần như không bị co; khi cần quên, fₖ nhỏ đi. Đây là ý tưởng "dòng lỗi không đổi" (constant error carousel) của bài báo gốc [@hochreiter1997]. Vì lúc khởi tạo fₖ ≈ σ(0) = 0,5 thì gradient vẫn co theo 0,5ᵏ, thực tế thường khởi tạo độ lệch cổng quên bằng 1 (fₖ ≈ 0,73) để mạng bắt đầu ở chế độ "thiên về nhớ" [@jozefowicz2015]; đây cũng là mặc định của Keras và được dùng cho các LSTM của chương, trừ biến thể b_f = 4 trong thí nghiệm nhớ xa (mục 4.3.4).

### 4.4.5. Nhìn vào các cổng khi LSTM làm việc

{{v:ch4.memory_gates_text}}

![Hình 4.8. LSTM (b_f = 4) đã huấn luyện ở bài nhớ ký hiệu đầu (T = 100). Trên: trung bình ba cổng của 6 đơn vị nhớ có |c| lớn nhất; dưới: ô nhớ cₜ của 6 đơn vị đó.](../../../figures/tieuluan/ch4_rnn/ch4_memory_gates.png){w=15}

Trên chuỗi giá thật, bức tranh kém "sạch" hơn nhiều, và đó là một phát hiện. Hình 4.9 cho LSTM của bài hồi quy đọc cùng 60 phiên S&P 500 như Hình 4.3. Cổng quên trung bình khoảng {{v:ch4.gate_f_mean}}, rất gần giá trị khởi tạo σ(1) ≈ 0,73; cổng vào và cổng ra khoảng {{v:ch4.gate_i_mean}} và {{v:ch4.gate_o_mean}}. Nguyên nhân là mô hình dừng sớm sau {{v:ch4.lstm_epochs}} epoch (ba hạt giống): trên dữ liệu gần như không có tín hiệu, loss validation tăng ngay khi mạng bắt đầu học, nên trọng số chỉ rời điểm khởi tạo một chút (mục 4.8.1). Dù vậy cơ chế cổng vẫn thấy rõ quanh cú sốc: ngày {{v:ch4.gate_f_min_date}}, cổng quên trung bình giảm xuống thấp nhất ({{v:ch4.gate_f_min}}), còn cổng vào tăng lên cao nhất ngày {{v:ch4.gate_i_max_date}} ({{v:ch4.gate_i_max}}): mạng "xóa" bớt trạng thái cũ và "ghi" thông tin của cú sốc. Bản đồ nhiệt của cₜ cho thấy dấu vết cú sốc nằm lại trong ô nhớ suốt nhiều tuần sau đó. Tự tương quan bậc 1 của cₜ là {{v:ch4.c_ac1}} (của hₜ trong LSTM là {{v:ch4.h_lstm_ac1}}), so với {{v:ch4.h_rnn_ac1}} của trạng thái ẩn SimpleRNN: ô nhớ là bộ nhớ chậm, trạng thái ẩn của SimpleRNN là bộ nhớ nhanh. Giá trị cổng được tính lại bằng tay theo (4.9)–(4.14) và khớp lớp `nn.LSTM` của PyTorch tới {{v:ch4.trace_gap}}.

![Hình 4.9. LSTM đọc 60 phiên S&P 500 đến 30/04/2025: giá đóng cửa (trên), ô nhớ cₜ của 32 đơn vị (giữa, xếp theo giá trị cuối) và trung bình cổng quên, vào, ra (dưới).](../../../figures/tieuluan/ch4_rnn/ch4_states_stock.png){w=16}

:::question 17
Explain the architecture of Long Short-Term Memory (LSTM). Describe the functions of the forget gate, input gate, output gate, cell state, and hidden state. (Giải thích kiến trúc LSTM; chức năng của cổng quên, cổng vào, cổng ra, ô nhớ và trạng thái ẩn.)
:::

:::answer
**Kiến trúc.** LSTM là một ô hồi quy có hai bộ nhớ: **ô nhớ** cₜ (dài hạn) chạy dọc chuỗi như băng chuyền, và **trạng thái ẩn** hₜ (ngắn hạn, đầu ra). Ba cổng sigmoid (giá trị 0–1) điều khiển việc xóa, ghi, đọc; tất cả tính từ xₜ và hₜ₋₁ (Hình 4.7):

- fₜ = σ(W_f xₜ + U_f hₜ₋₁ + b_f), iₜ = σ(W_i xₜ + U_i hₜ₋₁ + b_i), oₜ = σ(W_o xₜ + U_o hₜ₋₁ + b_o);
- nội dung ứng viên gₜ = tanh(W_g xₜ + U_g hₜ₋₁ + b_g);
- cₜ = fₜ ⊙ cₜ₋₁ + iₜ ⊙ gₜ;  hₜ = oₜ ⊙ tanh(cₜ).

**Chức năng.** *Cổng quên* chọn giữ bao nhiêu phần ô nhớ cũ (1 = giữ, 0 = xóa). *Cổng vào* chọn ghi bao nhiêu phần nội dung mới gₜ. *Ô nhớ* lưu thông tin dài hạn, chỉ bị sửa bằng nhân và cộng nên giữ được giá trị qua nhiều bước. *Cổng ra* chọn phần nào của ô nhớ được đưa ra. *Trạng thái ẩn* là đầu ra ở bước t, dùng cho dự báo và để tính các cổng ở bước sau. Ví dụ: cₜ₋₁ = 0,8, fₜ = 0,9, iₜ = 0,2, gₜ = −0,5, oₜ = 0,7 cho cₜ = 0,62, hₜ ≈ 0,386.

**Vì sao chữa được tiêu biến gradient.** ∂cₜ/∂cₜ₋₁ ≈ diag(fₜ): gradient qua băng chuyền chỉ nhân với cổng quên do mạng tự học, không nhân với U và đạo hàm tanh như SimpleRNN; khi fₜ ≈ 1, gradient đi xa mà không co.

**Minh họa trong chương.** {{v:ch4.q17_evidence}} Trên 60 phiên S&P 500 (Hình 4.9), cổng quên giảm xuống thấp nhất ({{v:ch4.gate_f_min}}) đúng ngày cú sập {{v:ch4.gate_f_min_date}} và cổng vào tăng ({{v:ch4.gate_i_max}}) ngay sau đó; ô nhớ có tự tương quan bậc 1 {{v:ch4.c_ac1}} so với {{v:ch4.h_rnn_ac1}} của trạng thái ẩn SimpleRNN, tức là nhớ lâu hơn hẳn.
:::

## 4.5. GRU: phiên bản gọn của LSTM

GRU (gated recurrent unit) của Cho và cộng sự [@cho2014] gộp ô nhớ và trạng thái ẩn làm một và chỉ dùng hai cổng: **cổng cập nhật** zₜ (trộn trạng thái cũ với ứng viên mới theo tỉ lệ nào) và **cổng đặt lại** rₜ (dùng bao nhiêu trạng thái cũ khi tạo ứng viên). Theo quy ước của PyTorch mà thực nghiệm sử dụng:

$$ z_t = \sigma\left(W_z x_t + U_z h_{t-1} + b_z\right), \qquad r_t = \sigma\left(W_r x_t + U_r h_{t-1} + b_r\right) $$ (4.16)

$$ n_t = \tanh\left(W_n x_t + b_n + r_t \odot \left(U_n h_{t-1} + b_{hn}\right)\right), \qquad h_t = (1 - z_t) \odot n_t + z_t \odot h_{t-1}. $$ (4.17)

Khi zₜ ≈ 1, hₜ ≈ hₜ₋₁ và gradient đi thẳng qua như băng chuyền của LSTM. Ví dụ hₜ₋₁ = 0,8, nₜ = −0,2, zₜ = 0,75 cho hₜ = 0,25 × (−0,2) + 0,75 × 0,8 = 0,55. GRU có ba khối thay vì bốn nên ít hơn LSTM khoảng một phần tư số tham số ({{v:ch4.gru_params}} so với {{v:ch4.lstm_params}} trong thực nghiệm). Các so sánh quy mô lớn cho thấy LSTM và GRU ngang nhau trên đa số bài toán, không kiến trúc nào thắng tuyệt đối [@jozefowicz2015].

## 4.6. So sánh RNN, LSTM, GRU với CNN-1D và Transformer

### 4.6.1. CNN một chiều và Transformer cho chuỗi

**CNN một chiều** quét một bộ lọc dọc trục thời gian: đầu ra tại bước t là tổ hợp tuyến tính của k bước liền nhau, z_t = Σⱼ Kⱼ x_{t−j} + b, rồi qua ReLU. Chồng nhiều lớp và dùng tích chập **giãn cách** (dilation) thì vùng nhìn tăng nhanh; mạng tích chập thời gian (TCN) cho thấy kiến trúc này cạnh tranh được với LSTM trên nhiều bài toán chuỗi [@bai2018tcn]. CNN-1D của thực nghiệm có hai lớp tích chập kích thước 5 (lớp sau giãn cách 2), vùng nhìn 13 phiên, rồi gộp trung bình toàn cửa sổ và bước cuối.

**Transformer** thay đệ quy bằng **tự chú ý** (self-attention) [@vaswani2017]: mỗi bước tạo ba vector truy vấn Q, khóa K, giá trị V, và

$$ \mathrm{Attention}(Q, K, V) = \mathrm{softmax}\left(\frac{Q K^{\top}}{\sqrt{d_k}}\right) V. $$ (4.18)

Mọi bước "nhìn" mọi bước khác trong cửa sổ cùng lúc: đường đi giữa hai bước bất kỳ chỉ dài 1 (thay vì T − t ở RNN), tính song song được, nhưng chi phí tăng theo T². Vì attention không biết thứ tự, cần cộng thêm mã hóa vị trí. Transformer của thực nghiệm có 2 khối, 4 đầu chú ý, d = 32 và vị trí học được. Với dự báo chuỗi thời gian, một số nghiên cứu chỉ ra Transformer không phải lúc nào cũng hơn mô hình tuyến tính đơn giản [@zeng2023], và cách chia chuỗi thành "miếng" (patch) giúp cải thiện đáng kể [@nie2023patchtst].

### 4.6.2. Bảng so sánh

Bảng 4.6. So sánh các kiến trúc cho dữ liệu chuỗi (số tham số tính cho cấu hình của thực nghiệm: 4 đặc trưng, 32 đơn vị, cửa sổ 60).
| Tiêu chí | SimpleRNN | LSTM | GRU | CNN-1D | Transformer |
|---|---|---|---|---|---|
| Cách xử lý chuỗi | tuần tự, một trạng thái hₜ | tuần tự, hₜ và ô nhớ cₜ, 3 cổng | tuần tự, hₜ, 2 cổng | cửa sổ cục bộ, song song | mọi cặp bước, song song |
| Tham số (thực nghiệm) | {{v:ch4.rnn_params}} | {{v:ch4.lstm_params}} | {{v:ch4.gru_params}} | {{v:ch4.cnn_params}} | {{v:ch4.tf_params}} |
| Phụ thuộc dài hạn | kém (tiêu biến gradient) | tốt | tốt | giới hạn bởi vùng nhìn | tốt trong cửa sổ |
| Tốc độ huấn luyện | nhanh nhưng tuần tự | chậm nhất trong nhóm hồi quy | trung bình | nhanh nhất | chậm trên CPU (T²) |
| Suy luận trực tuyến | rất rẻ, bộ nhớ cố định | rẻ, bộ nhớ cố định | rẻ | cần giữ cửa sổ | cần giữ cả cửa sổ |
| Điểm mạnh | đơn giản, ít tham số | nhớ có chọn lọc, ổn định | gần LSTM, gọn hơn | học mẫu hình cục bộ, ổn định | quan hệ xa, song song, mở rộng tốt |
| Giới hạn | nhớ ngắn, khó huấn luyện | tuần tự, khó song song | như LSTM | không có trạng thái, cửa sổ cố định | cần nhiều dữ liệu, chi phí T² |
| Ứng dụng điển hình | chuỗi ngắn, giảng dạy | chuỗi thời gian, tiếng nói, cảm biến | như LSTM, thiết bị nhỏ | ảnh, âm thanh, chuỗi có mẫu hình cục bộ | ngôn ngữ, mô hình nền tảng |

CNN hai chiều ở Chương 3 rất mạnh với ảnh vì ảnh có tính cục bộ và bất biến tịnh tiến theo không gian; với chuỗi, CNN-1D học tốt mẫu hình ngắn nhưng không có trạng thái mang theo. RNN và LSTM có trạng thái tích lũy theo thời gian, phù hợp tự nhiên với dữ liệu đến từng bước như giá cổ phiếu: mỗi phiên mới chỉ cần một bước cập nhật hₜ, không phải tính lại cả cửa sổ.

## 4.7. Thiết kế thực nghiệm dự báo cổ phiếu

### 4.7.1. Dữ liệu

Dữ liệu là giá ngày (mở, cao, thấp, đóng, đóng điều chỉnh, khối lượng) của {{v:ch4.n_tickers}} chuỗi tải qua thư viện yfinance từ Yahoo Finance [@yfinance2026]: {{v:ch4.n_us}} cổ phiếu vốn hóa lớn của Mỹ thuộc nhiều ngành (công nghệ, tài chính, y tế, năng lượng, tiêu dùng), chỉ số S&P 500 (^GSPC) và {{v:ch4.n_vn}} cổ phiếu lớn trên sàn HOSE (FPT, VNM, VCB, HPG), từ {{v:ch4.first}} đến phiên gần nhất {{v:ch4.last}}. Sau làm sạch, bảng `data/processed/stocks_daily_2015_2026.csv` có {{v:ch4.n_rows}} dòng (mã × phiên).

Dữ liệu Việt Nam trên yfinance **kém ổn định hơn** và được xử lý trung thực như sau: chỉ số VN-Index không có trên yfinance (mã ^VNINDEX báo không tồn tại, ^VNINDEX.VN chỉ có một phiên) nên không được dùng; chứng chỉ quỹ VN30 (E1VFVN30) có hàng trăm phiên khối lượng 0 nên bị loại; với cổ phiếu, yfinance chèn ngày nghỉ lễ với khối lượng 0 (đã loại) và có {{v:ch4.n_suspect}} phiên lợi suất vượt biên độ ±7% của HOSE, dấu hiệu giá chưa được điều chỉnh sau chia tách hoặc trả cổ tức bằng cổ phiếu. Các phiên này được đánh dấu và mọi cửa sổ chứa chúng bị loại khỏi mẫu. Một phiên khối lượng 0 của ^GSPC (lỗi dữ liệu) được coi là giá trị thiếu.

Bảng 4.7. Thống kê mô tả 19 chuỗi (lợi suất log ngày, toàn giai đoạn).
{{t:ch4.data}}

![Hình 4.10. Giá điều chỉnh của 6 mã tiêu biểu (phiên đầu = 1, thang log) và ba giai đoạn train (2015–2022), validation (2023–2024), test (2025 – 12/2026).](../../../figures/tieuluan/ch4_rnn/ch4_data.png){w=16}

Bảng 4.7 và Hình 4.11 cho thấy một đặc điểm quan trọng: tự tương quan bậc 1 của lợi suất các mã Mỹ đều âm, {{v:ch4.ac_neg_sig}}/{{v:ch4.n_us_series}} chuỗi vượt ngưỡng ý nghĩa ±{{v:ch4.ac_band}} (S&P 500: {{v:ch4.ac_gspc}}), tức có xu hướng đảo chiều nhẹ ngày kế tiếp; bốn mã Việt Nam có tự tương quan nằm trong khoảng {{v:ch4.ac_vn_min}} đến {{v:ch4.ac_vn_max}}, không khác 0 có ý nghĩa. Tỉ lệ phiên tăng của mã Việt Nam dưới 50% một phần vì {{v:ch4.vn_flat}} số phiên có giá đóng cửa không đổi (bước giá tối thiểu lớn), được tính vào nhóm "không tăng".

![Hình 4.11. Tự tương quan bậc 1 của lợi suất ngày từng mã; dải xám là vùng ±1,96/√n không khác 0 có ý nghĩa ở mức 5%.](../../../figures/tieuluan/ch4_rnn/ch4_autocorr.png){w=15}

### 4.7.2. Đặc trưng, cửa sổ trượt và chống rò rỉ dữ liệu

Mỗi phiên t của một mã có bốn đặc trưng: lợi suất log rₜ, biên độ log(cao/thấp), log(đóng/mở) và log khối lượng trừ trung bình 20 phiên gần nhất (kết thúc tại t). Mỗi mẫu là cửa sổ {{v:ch4.window}} phiên liên tiếp (ma trận 60 × 4); nhãn hồi quy là lợi suất phiên kế tiếp rₜ₊₁, nhãn phân loại là 1 nếu rₜ₊₁ > 0. Mười chín mã được gộp chung để huấn luyện một mô hình (mô hình "toàn cục"), giúp có đủ mẫu: {{v:ch4.n_train}} mẫu train, {{v:ch4.n_val}} validation, {{v:ch4.n_test}} test.

Ba quy tắc chống rò rỉ thông tin tương lai (look-ahead bias) [@lopezdeprado2018]:

1. **Chia theo thời gian của nhãn**: train gồm nhãn từ {{v:ch4.train_first}} đến {{v:ch4.train_last}}, validation từ {{v:ch4.val_first}} đến {{v:ch4.val_last}}, test từ {{v:ch4.test_first}} đến {{v:ch4.test_last}}. Test là giai đoạn gần nhất, mô hình chưa từng thấy, và được dùng đúng một lần.
2. **Chuẩn hóa bằng thống kê train**: mỗi đặc trưng của mỗi mã được trừ trung bình và chia độ lệch chuẩn tính trên giai đoạn train của chính mã đó, rồi chặn trong [−8; 8]; validation và test dùng lại đúng các con số này.
3. **Không trộn cửa sổ giữa các tập**: hai cửa sổ liền kề chung 59/60 phiên; nếu trộn ngẫu nhiên rồi mới chia, gần như mọi mẫu test có "anh em sinh đôi" trong train và kết quả đẹp một cách giả tạo. Trộn thứ tự lô bên trong tập train thì hợp lệ.

**Dự báo lợi suất, không dự báo mức giá.** Nếu dự báo trực tiếp giá đóng cửa ngày mai, chỉ cần lấy giá hôm nay (không học gì) đã đạt R² = {{v:ch4.price_r2}} trên giai đoạn test của S&P 500, vì giá hôm nay và ngày mai gần như trùng nhau; sai số trung bình {{v:ch4.price_rmse}} điểm trông nhỏ so với mức {{v:ch4.price_level}} điểm. R² cao khi dự báo mức giá vì thế **không chứng minh khả năng dự báo**; nhiều kết quả "LSTM dự báo giá chính xác 99%" mắc đúng lỗi này. Chương dự báo lợi suất và đo bằng các chỉ số so với baseline ngây thơ.

### 4.7.3. Mô hình, huấn luyện và chỉ số đánh giá

Năm mạng sâu (PyTorch [@paszke2019]) có cùng đầu vào và cùng đầu ra một số: SimpleRNN, LSTM, GRU (một lớp, 32 đơn vị, lấy trạng thái bước cuối), CNN-1D và Transformer (mục 4.6.1). Tất cả huấn luyện bằng AdamW [@kingma2015adam] (tốc độ học 10⁻³, suy giảm trọng số 10⁻⁴), lô 256, cắt chuẩn gradient c = 1, dropout 0,1, tối đa 25 epoch và **dừng sớm** khi loss validation không giảm trong 4 epoch, giữ trọng số tốt nhất. Bài hồi quy dùng MSE trên lợi suất đã chuẩn hóa; bài phân loại dùng entropy chéo nhị phân. Mỗi kiến trúc huấn luyện với 3 hạt giống; dự báo cuối là trung bình 3 hạt giống. Để đối chiếu thư viện, LSTM được viết lại bằng Keras/TensorFlow [@chollet2015keras; @abadi2016] với cùng kiến trúc. Toàn bộ thí nghiệm cổ phiếu (kể cả độ nhạy theo cửa sổ) chạy khoảng {{v:ch4.stock_minutes}} phút trên CPU 3 luồng.

Các baseline: **lợi suất 0** (giá đi ngẫu nhiên: ngày mai bằng hôm nay), **trung bình lịch sử** của mã, **hồi quy tuyến tính Ridge** trên cửa sổ duỗi phẳng (240 biến); với bài hướng: **lớp đa số** (luôn đoán "tăng"), **lặp lại hướng hôm nay** và **hồi quy logistic**. Siêu tham số của Ridge và logistic chọn trên validation.

Chỉ số hồi quy là RMSE, MAE (đơn vị: % lợi suất ngày) và **R² ngoài mẫu** so với dự báo 0 [@campbell2008]:

$$ R^2_{\mathrm{oos}} = 1 - \frac{\sum_i \left(r_i - \hat{r}_i\right)^2}{\sum_i r_i^2}. $$ (4.19)

R²_oos > 0 nghĩa là tốt hơn dự báo ngây thơ. Để biết chênh lệch có ý nghĩa thống kê hay chỉ do may, dùng **kiểm định Diebold–Mariano** [@diebold1995]: với chuỗi chênh lệch sai số bình phương dₜ = eₜ²(mô hình) − eₜ²(ngây thơ), lấy trung bình theo ngày trên các mã (vì các mã cùng ngày biến động cùng chiều, không độc lập),

$$ \mathrm{DM} = \frac{\bar{d}}{\sqrt{\hat{\sigma}^2_{\mathrm{NW}} / n}}, $$ (4.20)

trong đó σ̂²_NW là phương sai dài hạn ước lượng theo Newey–West với 5 độ trễ [@newey1987], kèm hiệu chỉnh mẫu nhỏ của Harvey, Leybourne và Newbold [@harvey1997]; DM < 0 nghĩa là mô hình có sai số nhỏ hơn. Với bài hướng, khoảng tin cậy 95% của độ chính xác và của chênh lệch so với lớp đa số được tính bằng **bootstrap theo khối** 20 ngày liên tiếp (2.000 lần) [@kunsch1989], giữ được tương quan giữa các ngày gần nhau.

## 4.8. Kết quả và thảo luận

### 4.8.1. Hồi quy lợi suất ngày kế tiếp

Bảng 4.8. Kết quả hồi quy trên tập test ({{v:ch4.test_first}} – {{v:ch4.test_last}}, {{v:ch4.n_test}} mẫu của 19 mã). R² ngoài mẫu so với dự báo 0; DM: thống kê Diebold–Mariano so với dự báo 0 (p-value hai phía).
{{t:ch4.regression}}

![Hình 4.12. R² ngoài mẫu trên test của các mô hình so với dự báo lợi suất 0, kèm p-value của kiểm định Diebold–Mariano.](../../../figures/tieuluan/ch4_rnn/ch4_regression.png){w=15}

Kết quả chính rất rõ: **không mô hình nào tốt hơn dự báo ngây thơ một cách có ý nghĩa thống kê**. Dự báo "lợi suất ngày mai bằng 0" có RMSE {{v:ch4.naive_rmse}}%. Mô hình tốt nhất trên test là {{v:ch4.best_test_reg}} với RMSE {{v:ch4.best_test_rmse}}%, tức R² ngoài mẫu {{v:ch4.best_test_r2}}; Transformer ({{v:ch4.tf_r2}}), GRU ({{v:ch4.gru_r2}}) và CNN-1D ({{v:ch4.cnn_r2}}) cùng mức, nhưng p-value DM của mọi mạng sâu đều từ {{v:ch4.min_p_deep}} trở lên, rất xa ngưỡng 0,05. SimpleRNN ({{v:ch4.rnn_r2}}) và trung bình lịch sử ({{v:ch4.hist_mean_r2}}) không hơn dự báo 0. Mô hình duy nhất **khác** dự báo ngây thơ có ý nghĩa là Ridge, nhưng theo chiều **tệ hơn** (R² {{v:ch4.ridge_r2}}, p = {{v:ch4.ridge_p}}): với 240 biến, hồi quy tuyến tính học theo nhiễu của giai đoạn train.

Vì sao mạng sâu không tệ hơn như Ridge? Hình 4.13 trả lời: dự báo của LSTM và GRU **co sát về 0**, chỉ dao động ±0,1% trong khi lợi suất thật dao động ±2–9%. Dừng sớm chọn epoch tốt nhất là epoch 1–2 ở {{v:ch4.share_epoch_le2}} số lần huấn luyện (Hình 4.14): ngay khi mạng bắt đầu khớp các mẫu hình trong train, loss validation tăng. Nói cách khác, mạng sâu cộng dừng sớm tự học được bài học "đừng dự báo gì nhiều" — một kết quả đúng đắn khi tín hiệu gần như bằng 0. R² ngoài mẫu khoảng 0,5% có vẻ nhỏ nhưng cùng bậc với các nghiên cứu học máy quy mô lớn trên lợi suất cổ phiếu Mỹ, nơi R² ngoài mẫu theo tháng của mạng nơ-ron tốt nhất chỉ khoảng 0,4% [@gu2020]; bài học từ tài chính thực nghiệm là ở mức này, chênh lệch rất dễ là ngẫu nhiên nếu không kiểm định [@welch2008; @harvey2016].

![Hình 4.13. Lợi suất ngày thật của S&P 500 trên giai đoạn test (xám) và dự báo của LSTM, GRU (đường màu): dự báo co sát về 0.](../../../figures/tieuluan/ch4_rnn/ch4_predictions.png){w=16}

![Hình 4.14. Loss validation theo epoch của năm kiến trúc (hạt giống 0, bài hồi quy): tốt nhất ở 1–5 epoch đầu, sau đó quá khớp.](../../../figures/tieuluan/ch4_rnn/ch4_learning.png){w=13}

**Mỹ và Việt Nam.** Tách theo thị trường (Bảng 4.9), các mạng sâu có R² ngoài mẫu dương nhỏ trên 15 chuỗi Mỹ nhưng {{v:ch4.vn_all_negative}} trên 4 mã Việt Nam. Mô hình toàn cục học được chút ít từ hiện tượng đảo chiều ngắn hạn phổ biến ở các mã Mỹ (tự tương quan âm, Hình 4.11), hiện tượng không có ở bốn mã HOSE; với chỉ 4 trên 19 chuỗi, đặc thù của thị trường Việt Nam (biên độ ±7%, bước giá lớn, nhiều phiên đứng giá) bị lấn át.

Bảng 4.9. R² ngoài mẫu trên test tách theo thị trường.
{{t:ch4.market_reg}}

**Nhìn xa hơn có giúp không?** Bảng 4.10 thay độ dài cửa sổ của LSTM từ 10 đến 120 phiên. Validation tốt nhất ở cửa sổ {{v:ch4.window_best_val}} phiên; trên test R² ngoài mẫu dao động trong khoảng {{v:ch4.window_r2_min}} đến {{v:ch4.window_r2_max}}, chênh lệch nằm trong biên nhiễu. Khả năng nhớ xa của LSTM không đem lại lợi ích vì trong lợi suất ngày gần như không có phụ thuộc dài hạn để nhớ.

Bảng 4.10. LSTM với các độ dài cửa sổ khác nhau (3 hạt giống mỗi cửa sổ).
{{t:ch4.windows}}

### 4.8.2. Phân loại hướng tăng/giảm

Bảng 4.11. Kết quả phân loại hướng trên test; khoảng tin cậy 95% và p-value (một phía, mô hình hơn lớp đa số) bằng bootstrap khối 20 ngày.
{{t:ch4.direction}}

![Hình 4.15. Độ chính xác hướng trên test với khoảng tin cậy 95%; vạch đứt đỏ là lớp đa số (luôn đoán "tăng").](../../../figures/tieuluan/ch4_rnn/ch4_direction.png){w=15}

Giai đoạn test có tỉ lệ phiên tăng {{v:ch4.test_up}}, nên lớp đa số (luôn đoán "tăng", học từ tỉ lệ {{v:ch4.train_up}} của train) đạt {{v:ch4.majority_acc}}. Mô hình học tốt nhất trên test là {{v:ch4.best_dir}} với {{v:ch4.best_dir_acc}}, hơn lớp đa số {{v:ch4.best_dir_diff}} điểm phần trăm, p = {{v:ch4.best_dir_p}}: chưa đạt mức ý nghĩa 5%. ROC-AUC cao nhất là {{v:ch4.best_auc_model}} ({{v:ch4.best_auc}}), cho thấy một khả năng xếp hạng rất yếu. Các mạng dự báo "tăng" ở phần lớn mẫu (LSTM: {{v:ch4.lstm_share_up}}), tức chủ yếu học lại xu hướng tăng dài hạn của cổ phiếu. Quy tắc "lặp lại hướng hôm nay" đạt {{v:ch4.persist_acc}}, dưới 50%, đúng như tự tương quan âm của lợi suất Mỹ dự đoán. Tách theo thị trường, lớp đa số đúng {{v:ch4.dir_us_majority}} ở Mỹ nhưng chỉ {{v:ch4.dir_vn_majority}} ở Việt Nam, vì các mã HOSE có nhiều phiên giảm hoặc đứng giá trong 2025–2026.

**Mô hình được chọn theo validation.** Nếu chọn mô hình tốt nhất bằng validation (đúng quy trình, không nhìn test), bài hồi quy chọn {{v:ch4.sum_best_reg}} (RMSE test {{v:ch4.sum_rmse}}% so với {{v:ch4.sum_naive_rmse}}% của dự báo 0, p DM = {{v:ch4.sum_dm_p}}), bài hướng chọn {{v:ch4.sum_best_dir}} (độ chính xác {{v:ch4.sum_dir_acc}} so với {{v:ch4.sum_majority}}, p = {{v:ch4.sum_dir_p}}). Đây là các con số được báo cáo Project dùng lại.

### 4.8.3. LSTM sáu lớp: hợp của các hàm, ba cách cài đặt, ba bộ dữ liệu

Phần này dùng một mạng sâu hơn, có **sáu lớp có tham số**: một lớp tuyến tính, ba lớp LSTM chồng nhau, hai lớp tuyến tính.

$$ f=D_6\circ R\circ D_5\circ \mathrm{last}\circ \mathrm{LSTM}_4\circ \mathrm{LSTM}_3\circ \mathrm{LSTM}_2\circ R\circ D_1 $$

![Hình 4.16. LSTM sáu lớp dưới dạng hợp các hàm. Hộp đậm là hàm có tham số.](../../../figures/tieuluan/ch4_rnn/ch4_chain.png){w=16}

Bảng 4.12. Từng hàm trong LSTM sáu lớp.
| Hàm | Công thức | Làm gì | Khi đi ngược | Keras / PyTorch |
|---|---|---|---|---|
| D₁ | xₜW + b ở mỗi bước t | đưa d đặc trưng lên 24 chiều | theo x: δWᵀ; theo W: xᵀδ | `Dense(24)` / `nn.Linear` |
| R | max(0, z) | tạo phi tuyến | cho gradient qua nơi z > 0 | `"relu"` / `torch.relu` |
| LSTM | (4.9)–(4.14) | đọc chuỗi theo thứ tự, giữ trí nhớ trong ô cₜ | BPTT từ bước T về 1; đường qua cₜ chỉ nhân với cổng quên | `LSTM(24)` / `nn.LSTM` |
| last | (h₁, …, h_T) → h_T | lấy bản tóm tắt cả chuỗi | gradient chỉ trả về bước T | `return_sequences=False` / `h[:, -1]` |
| D₅, D₆ | hW + b | đổi trí nhớ thành một con số dự báo | như D₁ | `Dense` / `nn.Linear` |

Bản thân ô LSTM cũng là hợp của các hàm nhỏ hơn: nối hₜ₋₁ với xₜ, nhân ma trận, sigmoid hoặc tanh, rồi nhân và cộng từng phần tử. Bản NumPy (tệp `numpy_lstm.py`) viết đúng các bước đó:

```
u = np.concatenate([x[:, t], h], axis=1)            # nối đầu vào với trạng thái cũ
z = u @ W + b                                       # một phép nhân cho cả bốn khối
i, f, g, o = sigmoid(z[:, :H]), sigmoid(z[:, H:2*H]), np.tanh(z[:, 2*H:3*H]), sigmoid(z[:, 3*H:])
c = f * c + i * g                                   # quên bớt cái cũ, ghi thêm cái mới
h = o * np.tanh(c)                                  # phần trí nhớ được đưa ra ngoài
# Keras:   Sequential([Dense(24, "relu"), LSTM(24, return_sequences=True), LSTM(24, return_sequences=True),
#                      LSTM(24), Dense(12, "relu"), Dense(1)])
# PyTorch: nn.Linear(d, 24) → nn.LSTM(24, 24) × 3 → nn.Linear(24, 12) → nn.Linear(12, 1)
```

Mạng có {{v:deep4.layer_sum}} = {{v:deep.cgm.params}} tham số (với một đặc trưng vào). BPTT tự viết được kiểm tra với đạo hàm số ở {{v:deep4.gc_n}} tham số chọn ngẫu nhiên của cả sáu lớp: sai số tương đối trung bình {{v:deep4.gc_mean}}, lớn nhất {{v:deep4.gc_max}}. Ba bản dùng chung trọng số khởi tạo, thứ tự lô, Adam và cắt chuẩn gradient ở 1. Với đường huyết và PM2.5, mạng dự báo **phần thay đổi** so với giá trị cuối; với cổ phiếu, mạng dự báo lợi suất.

Bảng 4.13. LSTM sáu lớp cài bằng ba cách, so với hai mốc, trên tập test của ba bộ chuỗi. Điểm kỹ năng = 1 − MSE / MSE của mốc ngây thơ: 0 là ngang mốc, 1 là hoàn hảo. Đơn vị RMSE và MAE: mg/dL, µg/m³, % lợi suất.
{{t:deep4.compare}}

![Hình 4.17. Dự báo của LSTM sáu lớp (bản NumPy) trên một đoạn test của đường huyết và PM2.5.](../../../figures/tieuluan/ch4_rnn/ch4_deep_forecast.png){w=16}

**Nhận xét.**

- **Ba cách cài tương đương** trên cả ba bộ; điểm kỹ năng là {{v:deep.cgm.skill}} (đường huyết), {{v:deep.pm25.skill}} (PM2.5) và gần 0 (cổ phiếu).
- **Đường huyết: LSTM hữu ích rõ rệt.** RMSE {{v:deep.cgm.rmse}} mg/dL, so với {{v:deep.cgm.naive.rmse}} khi giữ nguyên giá trị cuối và {{v:deep.cgm.lin.rmse}} của hồi quy Ridge, trên những người mạng chưa từng thấy.
- **PM2.5: LSTM hơn mốc giữ nguyên nhưng thua hồi quy Ridge** (điểm kỹ năng {{v:deep.pm25.lin.skill}}). Quan hệ ở đây gần tuyến tính, nên mô hình đơn giản đã đủ.
- **Cổ phiếu: không mô hình nào hơn việc đoán 0**, đúng với kết quả ở mục 4.8.1.

Cùng một mạng cho ba kết quả rất khác nhau. Điều quyết định là chuỗi có chứa thông tin về tương lai hay không, chứ không phải độ sâu của mạng.

## 4.9. RNN/LSTM cho chuỗi thời gian cổ phiếu: phù hợp ở đâu, giới hạn ở đâu

**Vì sao RNN/LSTM phù hợp về mặt cấu trúc.** (1) Dữ liệu giá đến tuần tự từng phiên, có thứ tự và phụ thuộc thời gian; RNN mô hình hóa đúng cấu trúc đó bằng trạng thái hₜ cập nhật mỗi phiên, xử lý được chuỗi độ dài thay đổi với số tham số cố định. (2) LSTM có thể giữ thông tin về chế độ thị trường (biến động cao hay thấp, xu hướng) qua nhiều tuần nhờ ô nhớ, như ô nhớ giữ dấu vết cú sốc tháng 4/2025 ở Hình 4.9. (3) Cổng cho phép phản ứng phi tuyến với cú sốc: xóa trí nhớ cũ khi có thông tin lớn. (4) Suy luận trực tuyến rẻ: mỗi phiên mới một bước cập nhật. (5) Dễ kết hợp nhiều đặc trưng (giá, khối lượng, chỉ báo, tin tức) và nhiều mã trong một mô hình. Fischer và Krauss cho thấy LSTM vượt rừng ngẫu nhiên và mạng truyền thẳng khi xếp hạng cổ phiếu S&P 500 giai đoạn 1992–2015 [@fischer2018].

**Giới hạn, đã thấy trong chính thực nghiệm.**

- **Thị trường hiệu quả**: giá quá khứ chứa rất ít thông tin về lợi suất ngày mai [@fama1970]. Kiến trúc tốt đến đâu cũng không tạo ra tín hiệu ở nơi tín hiệu không tồn tại; lợi thế của LSTM trong nghiên cứu của Fischer và Krauss gần như biến mất sau chi phí từ khoảng năm 2010 [@fischer2018].
- **Phi dừng**: phân phối thay đổi theo thời gian (độ lệch chuẩn lợi suất {{v:ch4.train_sd}}% → {{v:ch4.val_sd}}% → {{v:ch4.test_sd}}%), quy luật học trên 2015–2022 có thể không còn đúng ở 2025–2026; cần huấn luyện lại định kỳ và kiểm tra trên giai đoạn gần nhất.
- **Rò rỉ dữ liệu**: chuẩn hóa trên toàn bộ dữ liệu, trộn cửa sổ trước khi chia, dùng RNN hai chiều, hay dự báo mức giá rồi báo R² ≈ {{v:ch4.price_r2}} đều tạo ảo giác về độ chính xác.
- **Quá khớp và kiểm định bội**: thử nhiều kiến trúc, nhiều cửa sổ rồi chỉ báo cáo cấu hình đẹp nhất trên test là một dạng quá khớp backtest [@bailey2014]; chương chọn mô hình trên validation, kiểm định DM/bootstrap và báo cáo mọi cấu hình đã thử.
- **Chi phí giao dịch và ràng buộc thực tế**: lợi thế 0,5–0,7 điểm phần trăm độ chính xác hướng dễ bị phí giao dịch xóa sạch; thị trường Việt Nam còn có chu kỳ thanh toán T+2.

Kết luận thực tế: RNN/LSTM là công cụ phù hợp về **dạng** dữ liệu, nhưng với lợi suất ngày chỉ dựa trên giá quá khứ, kỳ vọng hợp lý là "không thua ngây thơ", không phải "dự báo chính xác". Giá trị lớn hơn thường đến từ dự báo **biến động** (vốn có tính tự tương quan mạnh), từ thông tin ngoài giá (báo cáo tài chính, tin tức), hay từ mô hình phức tạp được điều chuẩn đúng cách trên dữ liệu chéo rất lớn [@kelly2024virtue; @jiang2021dlstock].

:::question 18
Compare RNN, LSTM, and CNN. Discuss their strengths, limitations, and suitable applications. Explain why RNN or LSTM may be appropriate for stock time-series prediction. (So sánh RNN, LSTM và CNN: điểm mạnh, giới hạn, ứng dụng phù hợp; vì sao RNN/LSTM có thể phù hợp cho dự báo chuỗi giá cổ phiếu.)
:::

:::answer
**So sánh (Bảng 4.6).**

- **RNN (SimpleRNN):** đọc tuần tự, một trạng thái hₜ = tanh(W xₜ + U hₜ₋₁ + b). Mạnh: đơn giản, ít tham số ({{v:ch4.rnn_params}} trong thực nghiệm), bộ nhớ cố định. Giới hạn: tiêu biến gradient nên nhớ ngắn, khó huấn luyện. Ứng dụng: chuỗi ngắn.
- **LSTM:** thêm ô nhớ cₜ và ba cổng quên/vào/ra. Mạnh: nhớ có chọn lọc qua hàng trăm bước, huấn luyện ổn định. Giới hạn: gấp 4 lần tham số ({{v:ch4.lstm_params}}), tuần tự nên khó song song. Ứng dụng: chuỗi thời gian, tiếng nói, cảm biến y tế, văn bản trước thời Transformer.
- **CNN:** bộ lọc trượt học mẫu hình cục bộ, tính song song. Mạnh: nhanh, ổn định, rất tốt với ảnh (Chương 3) và mẫu hình ngắn trong chuỗi. Giới hạn: không có trạng thái, chỉ nhìn trong vùng nhìn cố định. Ứng dụng: ảnh, âm thanh; CNN-1D/TCN cho chuỗi.

**Vì sao RNN/LSTM phù hợp với chuỗi cổ phiếu.** Giá đến tuần tự, phụ thuộc thời gian; trạng thái hₜ cập nhật mỗi phiên, nhận chuỗi độ dài bất kỳ; ô nhớ LSTM giữ thông tin về chế độ thị trường và cú sốc (Hình 4.9: dấu vết cú sập 04/04/2025 nằm lại trong ô nhớ nhiều tuần); cổng phản ứng phi tuyến; suy luận trực tuyến rẻ; gộp được nhiều đặc trưng và nhiều mã.

**Nhưng thực nghiệm (19 mã, test 2025 – 12/2026) cho thấy giới hạn.** Dự báo lợi suất ngày mai bằng 0 có RMSE {{v:ch4.naive_rmse}}%; LSTM {{v:ch4.lstm_rmse}}% (R² ngoài mẫu {{v:ch4.lstm_r2}}), GRU {{v:ch4.gru_r2}}, CNN-1D {{v:ch4.cnn_r2}}, Transformer {{v:ch4.tf_r2}}, SimpleRNN {{v:ch4.rnn_r2}}; kiểm định Diebold–Mariano p ≥ {{v:ch4.min_p_deep}}, tức **không mô hình nào hơn ngây thơ có ý nghĩa**. Độ chính xác hướng tốt nhất {{v:ch4.best_dir_acc}} so với {{v:ch4.majority_acc}} của lớp đa số (p = {{v:ch4.best_dir_p}}). Lý do: thị trường gần hiệu quả, tín hiệu cực nhỏ, dữ liệu phi dừng. Phải tránh rò rỉ dữ liệu: dự báo **mức giá** bằng giá hôm nay đã cho R² = {{v:ch4.price_r2}} mà không học gì. Ngược lại, trên chuỗi có quy luật như đường huyết, LSTM sáu lớp giảm RMSE từ {{v:deep.cgm.naive.rmse}} xuống {{v:deep.cgm.rmse}} mg/dL (Bảng 4.13). Vì vậy LSTM phù hợp về dạng dữ liệu, nhưng cần đánh giá so với baseline ngây thơ và kiểm định ý nghĩa trước khi tin vào bất kỳ "độ chính xác" nào.
:::

## 4.10. Xu hướng mới: từ LSTM đến mô hình không gian trạng thái và mô hình nền tảng

Từ năm 2017, Transformer gần như thay thế RNN trong xử lý ngôn ngữ nhờ huấn luyện song song [@vaswani2017]. Nhưng chi phí T² của attention và nhu cầu suy luận tuần tự với bộ nhớ cố định đã mở ra một "thời kỳ phục hưng" của mô hình hồi quy từ năm 2023. Ý tưởng chung là thiết kế phép cập nhật trạng thái **tuyến tính theo trạng thái** để vừa huấn luyện song song bằng phép quét (parallel scan) như Transformer, vừa suy luận như RNN (Bảng 4.14).

Bảng 4.14. Một số hướng mô hình chuỗi mới (2022–2026).
| Mô hình | Năm, nơi công bố | Ý tưởng chính |
|---|---|---|
| S4 [@gu2022s4] | ICLR 2022 | Mô hình không gian trạng thái (SSM) có cấu trúc: hₜ = A hₜ₋₁ + B xₜ, yₜ = C hₜ; tính song song bằng tích chập |
| Mamba [@gu2023mamba] | 2023 | SSM "chọn lọc": A, B, C phụ thuộc đầu vào, đóng vai trò như cổng của LSTM; độ phức tạp tuyến tính theo T |
| Mamba-2, Mamba-3 [@dao2024mamba2; @lahoti2026mamba3] | ICML 2024; ICLR 2026 | Đối ngẫu SSM – attention; cải tiến cách cập nhật trạng thái |
| xLSTM [@beck2024xlstm] | NeurIPS 2024 | LSTM với cổng hàm mũ và ô nhớ dạng ma trận, mở rộng tới quy mô mô hình ngôn ngữ |
| minLSTM, minGRU [@feng2024minrnn] | 2024 | Bỏ phụ thuộc của cổng vào hₜ₋₁ để huấn luyện song song |
| RWKV-7 [@peng2025rwkv7] | 2025 | RNN cạnh tranh với Transformer ở quy mô mô hình ngôn ngữ |
| Titans [@behrouz2025titans] | 2025 | Bộ nhớ dài hạn được học ngay trong lúc suy luận |
| Chronos, Chronos-2 [@ansari2024chronos; @ansari2025chronos2] | TMLR 2024; 2025 | Mô hình nền tảng chuỗi thời gian: mã hóa giá trị thành token, dự báo zero-shot |
| TimesFM, Moirai [@das2024timesfm; @woo2024moirai] | ICML 2024 | Mô hình nền tảng dạng Transformer huấn luyện trên hàng trăm tỉ điểm dữ liệu |
| TiRex [@auer2025tirex] | NeurIPS 2025 | Bộ dự báo zero-shot xây trên xLSTM |
| Kronos [@shi2026kronos] | AAAI 2026 | Mô hình nền tảng cho dữ liệu nến giá (mở, cao, thấp, đóng, khối lượng) của 45 sàn |

Hai điểm đáng chú ý liên quan trực tiếp tới chương. Thứ nhất, các mô hình mới nhất vẫn dùng lại ý tưởng **cổng** và **trạng thái được cập nhật có chọn lọc** của LSTM năm 1997: tham số phụ thuộc đầu vào của Mamba đóng vai trò như cổng quên, còn TiRex xây trực tiếp trên xLSTM. Thứ hai, với tài chính, mô hình nền tảng như Kronos mở ra khả năng dự báo zero-shot cho thị trường ít dữ liệu như Việt Nam; nhưng khi đánh giá phải kiểm tra trên giai đoạn **sau** khi mô hình được công bố, vì dữ liệu tiền huấn luyện có thể đã chứa giai đoạn kiểm tra, và vẫn phải so với dự báo ngây thơ bằng kiểm định như mục 4.7.3.

## 4.11. Tiểu kết chương

Chương đã trình bày mạng nơ-ron hồi quy từ trạng thái ẩn của SimpleRNN, BPTT và phân tích tích Jacobian giải thích tiêu biến, bùng nổ gradient, đến LSTM (bốn phương trình cổng, ô nhớ, trạng thái ẩn) và GRU, rồi đặt chúng cạnh CNN-1D và Transformer. Thí nghiệm nhớ xa tổng hợp cho thấy trực tiếp các hiện tượng lý thuyết: {{v:ch4.summary_memory}} Trên 19 chuỗi giá thật đến 04/12/2026, năm kiến trúc sâu đều không vượt dự báo ngây thơ một cách có ý nghĩa thống kê (R² ngoài mẫu tốt nhất {{v:ch4.best_test_r2}}, p DM ≥ {{v:ch4.min_p_deep}}; độ chính xác hướng tốt nhất {{v:ch4.best_dir_acc}} so với {{v:ch4.majority_acc}}). Trong khi đó, LSTM sáu lớp, cài bằng NumPy, Keras và PyTorch với kết quả tương đương, có điểm kỹ năng {{v:deep.cgm.skill}} khi dự báo đường huyết và {{v:deep.pm25.skill}} với PM2.5 Hà Nội. Kết quả ở cổ phiếu là một phát hiện hợp lệ, nhất quán với giả thuyết thị trường hiệu quả, và là lý do chương nhấn mạnh quy trình đánh giá chặt: chia theo thời gian, chuẩn hóa bằng thống kê train, so với baseline và kiểm định ý nghĩa. Các hướng mới như Mamba, xLSTM và mô hình nền tảng chuỗi thời gian tiếp nối ý tưởng bộ nhớ có cổng của LSTM và là đối tượng phù hợp cho các nghiên cứu tiếp theo.
