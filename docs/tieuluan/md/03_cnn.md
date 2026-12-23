# CHƯƠNG 3. MẠNG NƠ-RON TÍCH CHẬP (CNN)

## 3.1. Mở đầu

Chương 2 đã trình bày mạng nơ-ron nhiều lớp (MLP) cho dữ liệu dạng bảng, nơi mỗi đặc trưng là một cột có ý nghĩa riêng. Ảnh là một loại dữ liệu khác hẳn: một ảnh màu 224 × 224 có hơn 150 nghìn con số, từng con số đứng riêng gần như không mang thông tin, ý nghĩa chỉ xuất hiện khi xét các điểm ảnh **cạnh nhau** (một nét cạnh, một vân bề mặt, một con mắt). Mạng nơ-ron tích chập (Convolutional Neural Network – CNN) được thiết kế để khai thác đúng cấu trúc không gian đó, và từ khi AlexNet thắng cuộc thi ImageNet năm 2012 [@krizhevsky2012] đã trở thành nền tảng của thị giác máy tính, trong đó có chẩn đoán hình ảnh y khoa.

Chương này trình bày CNN từ cơ bản đến ứng dụng, gắn với ba thực nghiệm có độ khó tăng dần (Bảng 3.1):

- **Fashion-MNIST**: minh họa phép tích chập và so sánh CNN với MLP để thấy lợi ích của tích chập.
- **CIFAR-10**: so sánh các kiến trúc từ nông đến sâu (có BatchNorm, Dropout, tăng cường dữ liệu, khối dư ResNet), trực quan hóa bộ lọc, bản đồ đặc trưng và Grad-CAM để thấy CNN học đặc trưng phân cấp như thế nào.
- **MedMNIST v2**: phân loại mức độ bệnh võng mạc do tiểu đường trên ảnh đáy mắt (RetinaMNIST) và tổn thương da (DermaMNIST), có học chuyển giao, đối chiếu trung thực với kết quả công bố; sau đó đi trọn quy trình phát triển một ứng dụng phân loại ảnh từ dữ liệu tới triển khai.

Ngoài ra, một CNN sáu lớp được cài bằng ba cách (NumPy tự viết, Keras, PyTorch) và chấm trên cả ba nhóm ảnh (mục 3.6.2).

Bảng 3.1. Ba nhóm dữ liệu ảnh dùng trong chương.
{{t:ch3.datasets}}

Toàn bộ thực nghiệm chạy trên CPU (giới hạn 3 luồng), tổng thời gian huấn luyện khoảng {{v:ch3.total_min}} phút; số epoch và kích thước mô hình được chọn để vừa với ngân sách này và được ghi rõ ở từng mục. Mã nguồn nằm trong gói `tieuluan/ch3_cnn/` (dữ liệu, mô hình, huấn luyện, trực quan hóa, suy luận), notebook minh họa là `notebooks/tieuluan/ch3_cnn.ipynb`.

### 3.1.1. Khảo sát dữ liệu

Liên kết tải: Fashion-MNIST ([github.com/zalandoresearch/fashion-mnist](https://github.com/zalandoresearch/fashion-mnist)), CIFAR-10 ([cs.toronto.edu/~kriz/cifar.html](https://www.cs.toronto.edu/~kriz/cifar.html)), MedMNIST v2 ([medmnist.com](https://medmnist.com/)). Đầu vào là mảng điểm ảnh từ 0 đến 255, được chia cho 255; đầu ra là mã lớp.

Bảng 3.2. Thống kê và một mẫu số của ba bộ ảnh (điểm ảnh đã chia 255; tám điểm ảnh ở hàng giữa của ảnh đầu tiên giữ thang gốc).
{{t:d3.stats}}

![Hình 3.1. Ảnh mẫu của từng lớp (trái) và số ảnh theo lớp (phải) của Fashion-MNIST, CIFAR-10 và DermaMNIST.](../../../figures/tieuluan/ch3_cnn/ch3_datasets.png){w=16}

**Nhận xét.** Fashion-MNIST và CIFAR-10 cân bằng tuyệt đối, nên độ chính xác là thước đo hợp lý. DermaMNIST mất cân bằng nặng: lớp nhiều nhất gấp {{v:d3.derma_ratio}} lần lớp ít nhất và chiếm {{v:d3.derma_major}} số ảnh, nên phải xem thêm macro-F1 (trung bình F1 của các lớp, mỗi lớp một phiếu). Độ khó cũng tăng dần: quần áo nằm giữa nền trống, vật thể CIFAR-10 có nền và góc chụp thay đổi, còn các tổn thương da rất giống nhau.

## 3.2. Vì sao cần mạng tích chập

### 3.2.1. Hạn chế của MLP với ảnh

Một MLP coi ảnh là một vector dài: ảnh 224 × 224 × 3 thành 150.528 đầu vào. Chỉ một lớp ẩn 1.000 nơ-ron đã cần 150.528 × 1.000 ≈ 150,5 triệu trọng số. Số tham số khổng lồ gây ba hệ quả: (1) cần rất nhiều dữ liệu để không quá khớp; (2) tốn bộ nhớ và tính toán; (3) quan trọng nhất, MLP **không biết hai điểm ảnh nào nằm cạnh nhau**: xáo trộn thứ tự điểm ảnh theo cùng một cách cho mọi ảnh không làm MLP học kém đi, nghĩa là nó bỏ phí cấu trúc không gian. Một chiếc giày dịch sang phải vài điểm ảnh là một vector hoàn toàn khác, nên MLP phải học lại mẫu đó ở từng vị trí.

### 3.2.2. Ba ý tưởng của CNN

CNN bắt nguồn từ quan sát sinh học của Hubel và Wiesel: mỗi tế bào ở vỏ não thị giác chỉ phản ứng với một vùng nhỏ của trường nhìn, và các tế bào được tổ chức theo tầng từ đơn giản (phản ứng với cạnh theo một hướng) đến phức tạp [@hubel1962]. Fukushima hiện thực hóa ý tưởng này trong Neocognitron [@fukushima1980]; LeCun và cộng sự kết hợp nó với lan truyền ngược thành LeNet-5 để đọc chữ số viết tay [@lecun1998]. Ba ý tưởng cốt lõi:

1. **Kết nối cục bộ (local connectivity)**: mỗi nơ-ron chỉ nhìn một ô nhỏ k × k của đầu vào (vùng tiếp nhận), vì các mẫu có ích như cạnh, góc, vân đều nhỏ và cục bộ.
2. **Dùng chung trọng số (weight sharing)**: cùng một bộ lọc được trượt qua mọi vị trí. Một bộ lọc 3 × 3 × 3 chỉ có 27 trọng số và một độ lệch dù ảnh lớn bao nhiêu; 64 bộ lọc như vậy có 64 × 28 = 1.792 tham số, so với 150,5 triệu của lớp kết nối đầy đủ ở trên.
3. **Đồng biến với phép dịch (translation equivariance)** và **bất biến cục bộ nhờ phép gộp (pooling)**: vì bộ lọc giống nhau ở mọi nơi, ảnh dịch đi thì bản đồ đặc trưng cũng dịch theo; phép gộp sau đó bỏ bớt thông tin vị trí chính xác, giúp mạng ít nhạy với dịch chuyển nhỏ.

Ba ý tưởng này là một **thiên kiến quy nạp (inductive bias)** phù hợp với ảnh: mạng được "dặn trước" rằng thế giới thị giác có tính cục bộ và lặp lại, nên học được với ít tham số và ít dữ liệu hơn. Mục 3.6 kiểm chứng điều này bằng số liệu trên Fashion-MNIST.

## 3.3. Kiến trúc của CNN

Một CNN điển hình gồm hai phần nối tiếp (Hình 3.2): **phần trích xuất đặc trưng** là chuỗi các khối [tích chập → hàm kích hoạt → gộp], biến ảnh thành các bản đồ đặc trưng ngày càng nhỏ về không gian nhưng nhiều kênh hơn; **phần phân loại** là một hoặc vài lớp kết nối đầy đủ kết thúc bằng softmax, biến đặc trưng thành xác suất các lớp.

![Hình 3.2. Kiến trúc CNN nhỏ dùng cho Fashion-MNIST: hai khối tích chập – ReLU – max-pooling trích xuất đặc trưng, sau đó làm phẳng và một lớp kết nối đầy đủ để phân loại 10 lớp.](../../../figures/tieuluan/ch3_cnn/ch3_architecture.png){w=16}

### 3.3.1. Lớp tích chập, bộ lọc và bản đồ đặc trưng

**Lớp tích chập (convolutional layer)** chứa F **bộ lọc (filter, kernel)**, mỗi bộ lọc là một khối trọng số kích thước C × k × k (C là số kênh của đầu vào, ví dụ 3 kênh màu RGB) cộng một độ lệch. Bộ lọc được trượt trên ảnh; tại mỗi vị trí, ta nhân từng phần tử của bộ lọc với vùng ảnh bên dưới rồi cộng lại thành một số. Tập các số thu được khi trượt khắp ảnh tạo thành một **bản đồ đặc trưng (feature map)**: nơi giá trị lớn là nơi xuất hiện mẫu hình mà bộ lọc "tìm kiếm". F bộ lọc cho F bản đồ đặc trưng, xếp chồng thành tensor đầu ra F × H' × W', cũng chính là đầu vào nhiều kênh của lớp tiếp theo. Trọng số bộ lọc **không do người thiết kế** mà được học bằng lan truyền ngược; Hình 3.6 ở mục 3.6 cho thấy các bộ lọc học được trên Fashion-MNIST và bản đồ đặc trưng tương ứng.

### 3.3.2. Hàm kích hoạt

Sau tích chập là một hàm kích hoạt phi tuyến áp dụng cho từng phần tử. Nếu không có nó, nhiều lớp tích chập chồng lên nhau vẫn chỉ tương đương một phép biến đổi tuyến tính. Hàm phổ biến nhất là ReLU [@nair2010]:

$$ \mathrm{ReLU}(z) = \max(0, z), \qquad \frac{\partial\, \mathrm{ReLU}}{\partial z} = \mathbb{1}[z > 0] $$ (3.1)

ReLU tính rất nhanh, không bão hòa ở miền dương nên gradient không bị triệt tiêu như sigmoid hay tanh, và tạo ra bản đồ đặc trưng thưa (nhiều giá trị bằng 0), giúp mạng sâu huấn luyện được [@krizhevsky2012]. Các biến thể như Leaky ReLU, GELU, SiLU được dùng trong kiến trúc mới (ConvNeXt, EfficientNet).

### 3.3.3. Lớp gộp

**Lớp gộp (pooling layer)** thu nhỏ bản đồ đặc trưng theo không gian, mỗi kênh xử lý độc lập và **không có tham số học**. Max-pooling 2 × 2 bước 2 giữ giá trị lớn nhất trong mỗi ô 2 × 2, giảm kích thước một nửa mỗi chiều; average-pooling lấy trung bình. Gộp có ba tác dụng: giảm khối lượng tính toán cho các lớp sau; mở rộng vùng tiếp nhận để các lớp sâu "nhìn" được vùng ảnh lớn hơn; và tạo tính bất biến với dịch chuyển nhỏ (dịch một điểm ảnh thường không đổi giá trị lớn nhất trong ô). Khi lan truyền ngược, gradient của max-pooling chỉ chảy về đúng vị trí đã đạt giá trị lớn nhất. Kiến trúc hiện đại thường dùng **gộp trung bình toàn cục (global average pooling – GAP)** ở cuối: mỗi kênh thu về một số, thay cho việc làm phẳng cả bản đồ, giúp giảm mạnh số tham số của phần phân loại.

### 3.3.4. Lớp kết nối đầy đủ và softmax

Sau khối trích xuất cuối, tensor đặc trưng được làm phẳng (hoặc GAP) thành vector **h** và đưa qua lớp kết nối đầy đủ (fully connected – FC) để tính điểm số z cho K lớp, rồi softmax đổi thành xác suất; mạng được huấn luyện bằng cách cực tiểu hóa entropy chéo với nhãn thật y:

$$ p_k = \frac{e^{z_k}}{\sum_{j=1}^{K} e^{z_j}}, \qquad \mathcal{L} = -\log p_y, \qquad \frac{\partial \mathcal{L}}{\partial z_k} = p_k - \mathbb{1}[k = y] $$ (3.2)

Gradient đơn giản ở (3.2) là điểm xuất phát của lan truyền ngược qua toàn mạng (mục 3.4.5).

### 3.3.5. Các thành phần bổ trợ

- **Chuẩn hóa theo lô (Batch Normalization – BN)** chuẩn hóa mỗi kênh về trung bình 0, phương sai 1 trên mini-batch rồi co giãn bằng hai tham số học được; giúp huấn luyện ổn định với tốc độ học lớn hơn [@ioffe2015].
- **Dropout** tắt ngẫu nhiên một tỉ lệ nơ-ron khi huấn luyện, buộc mạng không phụ thuộc vào vài đặc trưng riêng lẻ, giảm quá khớp [@srivastava2014].
- **Đường tắt (skip connection)** của ResNet cộng đầu vào của khối vào đầu ra, y = F(x) + x, để gradient đi thẳng về các lớp đầu, nhờ đó mạng hàng trăm lớp vẫn học được [@he2016].

Bảng 3.3 tính kích thước tensor và số tham số từng lớp của CNN nhỏ ở Hình 3.2. Có thể thấy hai lớp tích chập chỉ chiếm 1.248 tham số; phần lớn tham số nằm ở lớp kết nối đầy đủ cuối, đúng như nhận xét dẫn tới việc dùng GAP trong các kiến trúc sau này.

Bảng 3.3. Kích thước đầu ra và số tham số từng lớp của CNN nhỏ (ảnh vào 1 × 28 × 28).
{{t:ch3.layers}}

:::question 11
Explain the architecture of a Convolutional Neural Network (CNN). What are convolutional layers, filters, feature maps, activation functions, and pooling layers? (Giải thích kiến trúc CNN: lớp tích chập, bộ lọc, bản đồ đặc trưng, hàm kích hoạt và lớp gộp là gì?)
:::

:::answer
**Kiến trúc tổng quát.** CNN là mạng nơ-ron chuyên cho dữ liệu có cấu trúc lưới như ảnh, gồm hai phần nối tiếp: **phần trích xuất đặc trưng** là chuỗi khối [tích chập → hàm kích hoạt → gộp], và **phần phân loại** gồm lớp kết nối đầy đủ cùng softmax cho xác suất các lớp (Hình 3.2). Toàn bộ trọng số được học đầu–cuối bằng lan truyền ngược, cực tiểu entropy chéo.

**Lớp tích chập và bộ lọc.** Lớp tích chập chứa F **bộ lọc**, mỗi bộ lọc là khối trọng số C × k × k (C là số kênh vào) cộng một độ lệch. Bộ lọc trượt trên ảnh; tại mỗi vị trí, nhân từng phần tử với vùng ảnh bên dưới rồi cộng lại. Hai nguyên tắc làm nên hiệu quả: **kết nối cục bộ** (mỗi nơ-ron chỉ nhìn ô k × k) và **dùng chung trọng số** (một bộ lọc dùng cho mọi vị trí). Vì vậy 64 bộ lọc 3 × 3 trên ảnh RGB chỉ có 1.792 tham số.

**Bản đồ đặc trưng.** Kết quả trượt một bộ lọc là một **feature map**; giá trị lớn đánh dấu nơi xuất hiện mẫu hình bộ lọc tìm kiếm. F bộ lọc cho tensor F × H' × W', làm đầu vào nhiều kênh cho lớp sau.

**Hàm kích hoạt.** Áp dụng phi tuyến cho từng phần tử, thường là ReLU(z) = max(0, z) (công thức 3.1); thiếu nó thì nhiều lớp chồng nhau vẫn chỉ là một phép tuyến tính. ReLU tính nhanh và không làm gradient bị triệt tiêu ở miền dương.

**Lớp gộp.** Max-pooling 2 × 2 giữ giá trị lớn nhất mỗi ô, giảm kích thước một nửa mỗi chiều, không có tham số; nó giảm tính toán, mở rộng vùng tiếp nhận và tạo bất biến với dịch chuyển nhỏ. Cuối mạng thường dùng gộp trung bình toàn cục.

**Ví dụ trong chương.** CNN cho Fashion-MNIST: Conv 3×3 (8 bộ lọc) – ReLU – MaxPool → Conv 3×3 (16 bộ lọc) – ReLU – MaxPool → FC 784 → 10, tổng {{v:ch3.fm.nparams}} tham số (Bảng 3.3), đạt độ chính xác kiểm tra {{v:ch3.fm.small_acc}}. Hình 3.6 cho thấy 8 bộ lọc học được và các feature map của chúng trên ảnh một chiếc bốt. Mạng sâu hơn ở mục 3.6.2 có sáu lớp có tham số và được viết thành hợp của các hàm tích chập, ReLU, gộp, làm phẳng, kết nối đầy đủ và softmax.
:::

## 3.4. Phép tích chập và các siêu tham số

### 3.4.1. Định nghĩa

Với đầu vào **X** có C kênh và một bộ lọc **W** kích thước C × k × k, độ lệch b, giá trị bản đồ đặc trưng tại hàng i, cột j là

$$ Y_{i,j} = b + \sum_{c=1}^{C}\sum_{u=0}^{k-1}\sum_{v=0}^{k-1} W_{c,u,v}\, X_{c,\; s\cdot i + u - p,\; s\cdot j + v - p} $$ (3.3)

với s là bước trượt và p là số điểm đệm. Về mặt toán học, (3.3) là **tương quan chéo** (cross-correlation); phép tích chập đúng nghĩa lật bộ lọc 180° trước khi nhân. Vì bộ lọc được học, hai cách cho cùng khả năng biểu diễn, nên mọi thư viện học sâu đều cài (3.3) và vẫn gọi là "tích chập" [@goodfellow2016].

### 3.4.2. Ví dụ tính tay

Hình 3.3 tính phép tích chập một ảnh 5 × 5 với bộ lọc phát hiện cạnh dọc (cột trái +1, cột phải −1). Ô trên cùng bên trái của đầu ra (s = 1, p = 0) lấy vùng 3 × 3 đầu tiên của ảnh:

$$ Y_{0,0} = (1 + 0 + 2)\cdot 1 + (2 + 1 + 0)\cdot 0 + (0 + 3 + 1)\cdot(-1) = 3 - 4 = -1 $$ (3.4)

Trượt sang phải một ô và lặp lại cho đủ 3 × 3 vị trí, ta được ma trận đầu ra ở hình. Giá trị dương lớn (3 ở hàng giữa, cột phải) cho biết tại đó vùng bên trái sáng hơn bên phải, tức có một cạnh dọc. Với bước s = 2 và đệm p = 1, ảnh được bao bởi một viền số 0 thành 7 × 7, bộ lọc nhảy hai ô mỗi lần, đầu ra vẫn là 3 × 3 nhưng mỗi ô ứng với một vùng thưa hơn của ảnh. Hai ma trận kết quả trong hình được tính lại bằng mã (`figures.conv2d_numbers`) để đối chiếu với tính tay.

![Hình 3.3. Ví dụ số phép tích chập: ảnh 5 × 5, bộ lọc 3 × 3 phát hiện cạnh dọc. Bên trái: bước 1, không đệm, cửa sổ đầu tiên (viền cam) cho giá trị −1. Bên phải: đệm 1 điểm (ô xám) và bước 2.](../../../figures/tieuluan/ch3_cnn/ch3_conv_example.png){w=16}

### 3.4.3. Kích thước bộ lọc, bước trượt, phần đệm và số bộ lọc

Kích thước không gian của đầu ra theo mỗi chiều là [@dumoulin2016]

$$ n_{\text{out}} = \left\lfloor \frac{n_{\text{in}} + 2p - k}{s} \right\rfloor + 1 $$ (3.5)

và số tham số, số phép nhân–cộng (MAC) của một lớp tích chập là

$$ \#\text{tham số} = F\,(C\,k^2 + 1), \qquad \#\text{MAC} = n_{\text{out}}^2 \cdot F \cdot C\,k^2 $$ (3.6)

Vai trò của từng siêu tham số:

- **Kích thước bộ lọc k** quyết định vùng ảnh mỗi nơ-ron nhìn thấy. Bộ lọc lớn (5 × 5, 7 × 7, 11 × 11 như AlexNet) bắt được mẫu rộng nhưng tốn tham số theo k². VGG cho thấy chồng hai lớp 3 × 3 có cùng vùng tiếp nhận với một lớp 5 × 5 nhưng ít tham số hơn (18C² so với 25C²) và có thêm một lần phi tuyến [@simonyan2015]; vì vậy 3 × 3 là lựa chọn mặc định. Bộ lọc 1 × 1 không nhìn láng giềng mà chỉ trộn các kênh, dùng để tăng giảm số kênh với chi phí thấp.
- **Bước trượt s** là số điểm ảnh bộ lọc nhảy mỗi lần. s = 2 giảm kích thước đầu ra một nửa mỗi chiều và giảm tính toán bốn lần, nên thường được dùng thay cho lớp gộp để thu nhỏ ảnh (ResNet).
- **Phần đệm p** thêm viền (thường là số 0) quanh ảnh. Không đệm (*valid*) làm ảnh co lại k − 1 điểm sau mỗi lớp và điểm ảnh ở mép ít được "nhìn" hơn; đệm p = (k − 1)/2 với s = 1 (*same*) giữ nguyên kích thước, cho phép chồng nhiều lớp mà không mất thông tin ở mép.
- **Số bộ lọc F** là số đặc trưng khác nhau lớp đó học được, bằng số kênh của đầu ra. F lớn cho mô hình giàu khả năng hơn nhưng tốn tham số và tính toán tỉ lệ thuận. Quy ước phổ biến là tăng gấp đôi F mỗi khi giảm một nửa kích thước không gian (32 → 64 → 128), giữ khối lượng tính toán mỗi tầng xấp xỉ nhau.

Bảng 3.4 áp dụng (3.5) và (3.6) cho một ảnh 32 × 32 × 3: đổi bước từ 1 sang 2 giảm số phép nhân bốn lần mà không đổi số tham số; tăng số bộ lọc từ 16 lên 64 tăng cả hai bốn lần; bộ lọc 5 × 5 tốn gần gấp ba bộ lọc 3 × 3.

Bảng 3.4. Ảnh hưởng của kích thước bộ lọc k, bước s, phần đệm p và số bộ lọc F tới đầu ra (ảnh vào 32 × 32 × 3).
{{t:ch3.hyper}}

### 3.4.4. Vùng tiếp nhận

**Vùng tiếp nhận (receptive field)** của một nơ-ron là phần ảnh gốc ảnh hưởng tới giá trị của nó. Gọi r_l là vùng tiếp nhận và j_l là "bước nhảy" (khoảng cách giữa hai điểm kề nhau của bản đồ đặc trưng tính theo điểm ảnh gốc) sau lớp l, ta có công thức truy hồi

$$ r_l = r_{l-1} + (k_l - 1)\, j_{l-1}, \qquad j_l = j_{l-1}\, s_l, \qquad r_0 = j_0 = 1 $$ (3.7)

Với mạng kiểu VGG dùng cho CIFAR-10 ở mục 3.7 (ba khối, mỗi khối hai lớp 3 × 3, giữa các khối có max-pooling 2 × 2), vùng tiếp nhận sau khối 1, 2, 3 lần lượt là 6, 16 và 32 điểm ảnh: khối cuối "nhìn" được cả bức ảnh 32 × 32. Đây là cơ sở hình học của việc học đặc trưng phân cấp: lớp đầu chỉ có thể thấy chi tiết nhỏ, lớp sau mới có đủ "tầm nhìn" để nhận ra bộ phận và cả vật thể.

### 3.4.5. Tính tích chập hiệu quả và lan truyền ngược

Cài (3.3) bằng bốn vòng lặp lồng nhau rất chậm. Kỹ thuật **im2col** [@chellapilla2006im2col] "trải" mỗi cửa sổ C × k × k của ảnh thành một hàng của ma trận **X̃** (kích thước N·H'·W' × C·k²), xếp F bộ lọc thành ma trận **W̃** (F × C·k²); khi đó toàn bộ lớp tích chập là **một phép nhân ma trận** Ỹ = X̃ W̃ᵀ + b, được thư viện BLAS tối ưu. Lan truyền ngược cũng quy về nhân ma trận: với gradient đầu ra **G** = ∂L/∂Ỹ,

$$ \frac{\partial \mathcal{L}}{\partial \tilde{W}} = G^{\top} \tilde{X}, \qquad \frac{\partial \mathcal{L}}{\partial b} = \sum_{\text{hàng}} G, \qquad \frac{\partial \mathcal{L}}{\partial \tilde{X}} = G\, \tilde{W} $$ (3.8)

rồi phép ngược **col2im** cộng dồn gradient của các cửa sổ chồng lấn về đúng vị trí điểm ảnh. Bản cài NumPy của chương (`tieuluan/ch3_cnn/numpy_cnn.py`) làm đúng như vậy: im2col dùng `sliding_window_view` để lấy cửa sổ mà không sao chép dữ liệu, gradient trọng số là một phép nhân ma trận, max-pooling ghi nhớ vị trí lớn nhất để trả gradient. Đoạn cốt lõi của lớp tích chập:

```
def forward(self, x):
    self.cols = im2col(x, self.k, self.stride, self.pad)        # (N·Ho·Wo, C·k·k)
    out = self.cols @ self.W.reshape(F, -1).T + self.b          # một phép nhân ma trận
    return out.reshape(N, Ho, Wo, F).transpose(0, 3, 1, 2)

def backward(self, dout):
    d = dout.transpose(0, 2, 3, 1).reshape(-1, F)               # G
    self.dW = (d.T @ self.cols).reshape(self.W.shape)           # công thức (3.8)
    self.db = d.sum(axis=0)
    return col2im(d @ self.W.reshape(F, -1), self.x_shape, self.k, self.stride, self.pad)
```

:::question 12
Explain how a convolution operation works. Describe the roles of kernel size, stride, padding, and the number of filters. (Giải thích phép tích chập hoạt động thế nào; vai trò của kích thước kernel, bước trượt, phần đệm và số bộ lọc.)
:::

:::answer
**Cách hoạt động.** Một bộ lọc (kernel) là khối trọng số C × k × k. Nó được đặt lên góc trên trái của ảnh, nhân từng phần tử với vùng ảnh bên dưới, cộng lại và cộng độ lệch để được một số (công thức 3.3); sau đó trượt sang vị trí kế tiếp theo bước s và lặp lại cho tới hết ảnh. Các số thu được tạo thành một bản đồ đặc trưng. Ví dụ (Hình 3.3): ảnh 5 × 5, bộ lọc cạnh dọc [[1, 0, −1] × 3 hàng], cửa sổ đầu tiên cho (1 + 0 + 2) − (0 + 3 + 1) = −1; giá trị dương lớn xuất hiện ở nơi có cạnh sáng–tối theo chiều dọc. Trong thực tế, im2col biến cả phép trượt thành một phép nhân ma trận (mục 3.4.5).

**Kích thước đầu ra:** n_out = ⌊(n + 2p − k)/s⌋ + 1 (3.5). **Số tham số:** F(Ck² + 1) (3.6), không phụ thuộc kích thước ảnh.

**Vai trò các siêu tham số (Bảng 3.4, ảnh 32 × 32 × 3):**
- **Kích thước kernel k**: vùng ảnh mỗi nơ-ron nhìn thấy. k lớn bắt mẫu rộng nhưng tham số tăng theo k² (5 × 5 tốn 1.216 tham số so với 448 của 3 × 3 với 16 bộ lọc). Chồng hai lớp 3 × 3 có vùng tiếp nhận 5 × 5 mà rẻ hơn, nên 3 × 3 là mặc định; 1 × 1 dùng để trộn và đổi số kênh.
- **Bước trượt s**: số điểm bộ lọc nhảy mỗi lần. s = 2 thu nhỏ đầu ra còn 16 × 16 và giảm phép nhân bốn lần, thay cho lớp gộp.
- **Phần đệm p**: viền số 0 quanh ảnh. p = 0 (*valid*) làm ảnh co còn 30 × 30; p = 1 với k = 3 (*same*) giữ 32 × 32 và không bỏ sót điểm ảnh ở mép.
- **Số bộ lọc F**: số đặc trưng học được, bằng số kênh đầu ra; F từ 16 lên 64 tăng tham số và tính toán bốn lần. Thường tăng gấp đôi F mỗi khi giảm một nửa kích thước không gian.

**Liên hệ thực nghiệm.** Phép tích chập tự viết bằng NumPy cho gradient trùng PyTorch tới sai số {{v:deep3.grad}}; CNN sáu lớp cài bằng NumPy, Keras và PyTorch cho kết quả tương đương trên ba bộ ảnh (Bảng 3.8).
:::

## 3.5. Các kiến trúc CNN tiêu biểu và xu hướng mới

Lịch sử CNN là chuỗi các ý tưởng giải quyết lần lượt bài toán sâu hơn, rẻ hơn, chính xác hơn. Bảng 3.5 tóm tắt các mốc chính, kết quả lấy từ bài báo gốc trên tập ImageNet [@deng2009].

Bảng 3.5. Các kiến trúc CNN tiêu biểu (độ chính xác là top-1 trên tập kiểm định ImageNet do tác giả công bố, trừ khi ghi top-5 lỗi).
| Kiến trúc (năm) | Ý tưởng chính | Độ sâu | Tham số | Kết quả công bố |
|---|---|---|---|---|
| LeNet-5 (1998) [@lecun1998] | conv 5×5 – gộp – FC; lan truyền ngược đầu–cuối | 7 lớp | ~60 nghìn | đọc chữ số viết tay, séc ngân hàng |
| AlexNet (2012) [@krizhevsky2012] | ReLU, Dropout, tăng cường dữ liệu, huấn luyện trên GPU | 8 lớp | 60 triệu | top-5 lỗi 15,3% (ILSVRC 2012) |
| VGG-16 (2015) [@simonyan2015] | chỉ dùng conv 3×3 chồng sâu | 16 lớp | 138 triệu | top-5 lỗi 7,3% |
| GoogLeNet (2015) [@szegedy2015] | khối Inception: nhiều kích thước bộ lọc song song, conv 1×1 | 22 lớp | 6,8 triệu | top-5 lỗi 6,7% |
| ResNet (2016) [@he2016] | khối dư y = F(x) + x, BatchNorm | 18–152 lớp | 11,7–60 triệu | top-5 lỗi 3,6% (tổ hợp) |
| EfficientNet (2019) [@tan2019]; V2 (2021) [@tan2021efficientnetv2] | tìm kiến trúc tự động, co giãn đồng thời độ sâu – độ rộng – độ phân giải | B0–B7 | 5,3–66 triệu | top-1 84,3% (B7) |
| ViT (2021) [@dosovitskiy2021] | cắt ảnh thành mảnh 16×16, dùng Transformer thay tích chập | 12–32 khối | 86–632 triệu | top-1 88,6% khi tiền huấn luyện dữ liệu rất lớn |
| ConvNeXt (2022) [@liu2022convnext]; V2 (2023) [@woo2023convnextv2] | "hiện đại hóa" ResNet theo thiết kế của Transformer: kernel 7×7, LayerNorm, GELU | 4 tầng | 28–650 triệu | ngang hoặc hơn ViT cùng cỡ |

Ba bài học rút ra. Thứ nhất, **độ sâu** mang lại khả năng biểu diễn, nhưng chỉ khai thác được khi có kỹ thuật làm gradient chảy tốt (ReLU, BatchNorm, đường tắt): ResNet-152 sâu gấp 8 lần VGG mà ít tham số hơn. Thứ hai, **hiệu quả** dần quan trọng ngang độ chính xác: GoogLeNet, EfficientNet đạt kết quả tốt hơn với ít tham số hơn nhiều, mở đường cho mô hình chạy trên điện thoại. Thứ ba, từ 2021 Vision Transformer cho thấy thiên kiến quy nạp của tích chập không phải bắt buộc khi có dữ liệu tiền huấn luyện khổng lồ; nhưng ConvNeXt [@liu2022convnext] và các nghiên cứu gần đây như MambaOut [@yu2025mambaout] cho thấy CNN được thiết kế lại vẫn cạnh tranh sòng phẳng, đặc biệt khi dữ liệu và tài nguyên hạn chế. Trong ảnh y tế, đánh giá trên bộ MedMNIST+ năm 2025 với mười kiến trúc CNN và ViT kết luận CNN vẫn giữ vững hiệu năng so với ViT, và độ phân giải cao hơn không phải lúc nào cũng tốt hơn [@doerrich2025medmnistplus; @azad2024vitreview]. Các thực nghiệm dưới đây dùng ba đại diện thu nhỏ: CNN nông kiểu LeNet/AlexNet, CNN kiểu VGG có BatchNorm, và ResNet.

## 3.6. Thực nghiệm 1: Fashion-MNIST – cài đặt bằng ba cách và so sánh với MLP

### 3.6.1. Dữ liệu và thiết lập

Fashion-MNIST [@xiao2017fashion] gồm 70.000 ảnh xám 28 × 28 của 10 loại quần áo, giày dép, túi xách (hàng trên của Hình 3.6), được đề xuất để thay MNIST vốn đã quá dễ. Chương tách cố định 5.000 ảnh trong tập huấn luyện gốc làm tập kiểm định, còn {{v:ch3.fm.ntrain}} ảnh huấn luyện và 10.000 ảnh kiểm tra.

### 3.6.2. CNN sáu lớp: hợp của các hàm, ba cách cài đặt, ba bộ dữ liệu

CNN nhỏ ở Bảng 3.3 dùng để giải thích. Để so sánh ba cách cài đặt, chương dùng mạng sâu hơn, có **sáu lớp có tham số**: bốn lớp tích chập và hai lớp kết nối đầy đủ. Viết dưới dạng hợp các hàm:

$$ f=\mathrm{softmax}\circ D_6\circ R\circ D_5\circ F\circ P\circ R\circ C_4\circ R\circ C_3\circ P\circ R\circ C_2\circ R\circ C_1 $$

![Hình 3.4. CNN sáu lớp dưới dạng hợp các hàm. Hộp đậm là hàm có tham số.](../../../figures/tieuluan/ch3_cnn/ch3_chain.png){w=16}

Bảng 3.6. Từng hàm trong CNN sáu lớp.
| Hàm | Công thức | Làm gì | Khi đi ngược | Lớp NumPy | Keras / PyTorch |
|---|---|---|---|---|---|
| C (tích chập) | công thức (3.3) | trượt bộ lọc 3 × 3, tìm một mẫu hình ở mọi vị trí | công thức (3.8) | `Conv2D` | `Conv2D` / `nn.Conv2d` |
| R (ReLU) | max(0, z) | bỏ giá trị âm, tạo phi tuyến | cho gradient qua nơi z > 0 | `ReLU` | `"relu"` / `nn.ReLU` |
| P (gộp) | lớn nhất trong ô 2 × 2 | thu nhỏ một nửa, giữ tín hiệu mạnh nhất | trả gradient về đúng vị trí lớn nhất | `MaxPool2` | `MaxPooling2D` / `nn.MaxPool2d` |
| F (làm phẳng) | tensor → vector | nối phần ảnh với phần phân loại | đổi vector về hình dạng cũ | `Flatten` | `Flatten` / `nn.Flatten` |
| D (đầy đủ) | xW + b | kết hợp mọi đặc trưng | theo x: δWᵀ; theo W: xᵀδ | `Dense` | `Dense` / `nn.Linear` |
| softmax | eᶻᵏ / Σ eᶻʲ | đổi điểm số thành xác suất K lớp | đi với entropy chéo: p − onehot(y) | `softmax_cross_entropy` | `SparseCategoricalCrossentropy` / `CrossEntropyLoss` |

Bảng 3.7. Số tham số từng lớp (ảnh vào 1 × 28 × 28, 10 lớp).
{{t:deep3.layers}}

Vì mỗi hàm là một lớp Python có `forward` và `backward`, bản NumPy (tệp `exp_deep.py`) chỉ là một danh sách hàm: tính xuôi thì đi từ đầu tới cuối, tính ngược thì đi từ cuối về đầu.

```
# 1. NumPy tự viết                              # 2. Keras
layers = [Conv2D(c, 8), ReLU(),                 Sequential([Conv2D(8, 3, padding="same", activation="relu"),
          Conv2D(8, 8), ReLU(), MaxPool2(),                 Conv2D(8, 3, padding="same", activation="relu"),
          Conv2D(8, 16), ReLU(),                            MaxPooling2D(2), ...])
          Conv2D(16, 16), ReLU(), MaxPool2(),   # 3. PyTorch
          Flatten(), Dense(784, 64), ReLU(),    nn.Sequential(nn.Conv2d(c, 8, 3, padding=1), nn.ReLU(),
          Dense(64, K)]                                       nn.Conv2d(8, 8, 3, padding=1), nn.ReLU(), ...)
for layer in layers: x = layer.forward(x)
for layer in reversed(layers): grad = layer.backward(grad)
```

Ba bản **dùng chung trọng số khởi tạo** He, cùng thứ tự lô {{v:deep.fashion.batch}} ảnh, cùng Adam [@kingma2015adam] (η = 0,001). Keras [@chollet2015keras] xếp ảnh theo H × W × C còn NumPy và PyTorch [@paszke2019] theo C × H × W, nên trọng số được đổi trục khi chép sang. Trước khi huấn luyện, gradient tự viết được so với PyTorch trên cùng 32 ảnh: sai lệch tuyệt đối lớn nhất {{v:deep3.grad}}, đúng cỡ sai số làm tròn 32 bit. Mỗi bộ dùng {{v:deep.fashion.n_train}} ảnh huấn luyện ({{v:deep.derma.n_train}} với DermaMNIST) vì bản NumPy chậm.

Bảng 3.8. CNN sáu lớp cài bằng ba cách, so với hai mốc, trên tập test của ba bộ ảnh.
{{t:deep3.compare}}

![Hình 3.5. Độ chính xác trên validation theo epoch của ba bản cài đặt trên ba bộ ảnh.](../../../figures/tieuluan/ch3_cnn/ch3_deep_curves.png){w=16}

**Nhận xét.**

- **Ba cách cài tương đương**: độ chính xác {{v:deep.fashion.accuracy}} trên Fashion-MNIST, {{v:deep.cifar.accuracy}} trên CIFAR-10 và {{v:deep.derma.accuracy}} trên DermaMNIST. Chênh lệch nhỏ do sai số làm tròn tích lũy qua hàng trăm lần cập nhật.
- **Lợi ích của tích chập phụ thuộc độ khó của ảnh.** So với hồi quy logistic trên điểm ảnh, CNN hơn ít trên Fashion-MNIST ({{v:deep.fashion.lin.accuracy}}) nhưng hơn rất nhiều trên CIFAR-10 ({{v:deep.cifar.lin.accuracy}}), nơi vật thể nằm ở vị trí và nền khác nhau.
- **DermaMNIST cho thấy accuracy dễ đánh lừa**: luôn đoán lớp đông nhất đã đúng {{v:deep.derma.major.accuracy}}, nhưng macro-F1 chỉ {{v:deep.derma.major.macro_f1}}; CNN đạt macro-F1 {{v:deep.derma.macro_f1}}. Muốn tốt hơn cần học chuyển giao (mục 3.8).
- **Tốc độ**: trên Fashion-MNIST, bản NumPy mất {{v:deep.fashion.sec_numpy}} giây, Keras {{v:deep.fashion.sec_keras}} giây, PyTorch {{v:deep.fashion.sec_pytorch}} giây, vì thư viện dùng nhân tích chập đã tối ưu.

Hình 3.6 nhìn vào bên trong CNN nhỏ sau khi huấn luyện đầy đủ (mục 3.6.3): hàng 2 là 8 bộ lọc 3 × 3 của lớp tích chập đầu (đỏ là trọng số dương, xanh là âm), hàng 3 là 8 bản đồ đặc trưng tương ứng trên ảnh một chiếc bốt. Mỗi bộ lọc phản ứng với một kiểu chi tiết khác nhau: có bộ lọc làm nổi đường viền phía trên của chiếc bốt, có bộ lọc làm nổi đế giày, có bộ lọc tách nền khỏi vật. Ở lớp 2 (hàng cuối, 14 × 14), bản đồ đặc trưng thô hơn và mỗi kênh phản ứng với một vùng lớn hơn: phần nền phía trên, dải đế, đường dốc của cổ giày. Đây là dấu hiệu đầu tiên của tính phân cấp được phân tích kỹ ở mục 3.7.

![Hình 3.6. Hàng 1: mẫu 10 lớp của Fashion-MNIST. Hàng 2: ảnh vào và 8 bộ lọc lớp tích chập đầu đã học. Hàng 3: 8 bản đồ đặc trưng tương ứng. Hàng 4: 9 kênh đầu ra của khối tích chập thứ hai.](../../../figures/tieuluan/ch3_cnn/ch3_fashion_maps.png){w=16}

### 3.6.3. CNN so với MLP

Để thấy lợi ích của tích chập, bốn mô hình được huấn luyện trên toàn bộ {{v:ch3.fm.ntrain}} ảnh, {{v:ch3.fm.epochs_full}} epoch, cùng bộ tối ưu AdamW [@loshchilov2019adamw] với lịch tốc độ học một chu kỳ (OneCycle) [@smith2019onecycle], chọn epoch tốt nhất trên tập kiểm định: CNN nhỏ ở Bảng 3.3, CNN vừa (cùng kiến trúc nhưng 32 và 64 bộ lọc), MLP một lớp ẩn 128 nơ-ron và MLP hai lớp ẩn 512–256. Ngoài độ chính xác kiểm tra, mỗi mô hình còn được thử trên ảnh kiểm tra **bị dịch chuyển** 1–4 điểm ảnh theo bốn hướng (phần trống điền màu nền), một phép thử trực tiếp cho tính đồng biến với phép dịch.

Bảng 3.9. CNN và MLP trên Fashion-MNIST ({{v:ch3.fm.ntrain}} ảnh huấn luyện, {{v:ch3.fm.epochs_full}} epoch, không tăng cường dữ liệu).
{{t:ch3.cnn_vs_mlp}}

![Hình 3.7. Độ chính xác kiểm tra khi ảnh bị dịch chuyển: các CNN giảm chậm hơn MLP dù có ít tham số hơn nhiều.](../../../figures/tieuluan/ch3_cnn/ch3_shift.png){w=13}

Ba nhận xét từ Bảng 3.9 và Hình 3.7:

1. **Hiệu quả tham số.** CNN nhỏ với {{v:ch3.fm.small_params}} tham số đạt {{v:ch3.fm.small_acc}}, ngang MLP lớn 784–512–256 ({{v:ch3.fm.mlp2_acc}}) vốn có nhiều tham số gấp {{v:ch3.fm.ratio_mlp2_small}} lần, và hơn MLP 784–128 ({{v:ch3.fm.mlp1_acc}}). CNN vừa ({{v:ch3.fm.mid_params}} tham số, vẫn ít hơn MLP lớn {{v:ch3.fm.ratio_mlp2_mid}} lần) đạt {{v:ch3.fm.mid_acc}}, cao nhất trong bốn mô hình.
2. **Quá khớp.** Khoảng cách giữa độ chính xác huấn luyện và kiểm tra của hai MLP lớn hơn của hai CNN (so cột 3 và cột 4 của Bảng 3.9): MLP có xu hướng học thuộc mẫu điểm ảnh cụ thể thay vì học đặc trưng tổng quát.
3. **Bền với dịch chuyển.** Khi ảnh dịch 2 điểm ảnh, CNN nhỏ giảm {{v:ch3.fm.small_drop2}} (còn {{v:ch3.fm.small_shift2}}) trong khi MLP lớn giảm {{v:ch3.fm.mlp2_drop2}} (còn {{v:ch3.fm.mlp2_shift2}}). Tuy nhiên CNN cũng không bất biến hoàn toàn: dịch 4 điểm ảnh, độ chính xác của mọi mô hình đều giảm mạnh ({{v:ch3.fm.small_shift4}} với CNN nhỏ) vì Fashion-MNIST luôn căn vật ở giữa ảnh, mạng chưa từng thấy vật lệch tâm và lớp kết nối đầy đủ cuối cùng vẫn gắn với vị trí. Muốn bất biến hơn cần tăng cường dữ liệu bằng phép dịch hoặc dùng gộp trung bình toàn cục, đúng như các thiết kế ở mục 3.7.

Thiên kiến quy nạp của tích chập vì vậy mang lại lợi ích rõ ràng ngay cả trên ảnh nhỏ 28 × 28; trên ảnh lớn hơn, khi MLP cần hàng trăm triệu tham số, khoảng cách này còn lớn hơn nhiều.

## 3.7. Học đặc trưng phân cấp: thực nghiệm trên CIFAR-10

### 3.7.1. Dữ liệu và bốn cấu hình

CIFAR-10 [@krizhevsky2009cifar] gồm 60.000 ảnh màu 32 × 32 của 10 lớp vật thể (máy bay, ô tô, chim, mèo, hươu, chó, ếch, ngựa, tàu thủy, xe tải), khó hơn Fashion-MNIST nhiều vì nền phức tạp, vật có tư thế, màu sắc, tỉ lệ đa dạng. Chương dùng {{v:ch3.cifar.ntrain}} ảnh huấn luyện, 5.000 ảnh kiểm định và 10.000 ảnh kiểm tra, chuẩn hóa từng kênh màu theo trung bình và độ lệch chuẩn của tập huấn luyện. Bốn cấu hình đi từ đơn giản đến hiện đại:

- **A. CNN nông**: hai lớp tích chập 5 × 5 (32, 64 bộ lọc) xen max-pooling, rồi hai lớp kết nối đầy đủ 4096 → 128 → 10, không BatchNorm, không Dropout (kiểu LeNet/AlexNet thu nhỏ). Phần lớn tham số nằm ở lớp kết nối đầy đủ.
- **B. CNN sâu kiểu VGG**: sáu lớp tích chập 3 × 3 chia ba khối (16–32–64 bộ lọc), mỗi lớp có BatchNorm, sau mỗi khối là max-pooling và Dropout 0,2; cuối là gộp trung bình toàn cục, Dropout 0,4 và một lớp kết nối đầy đủ.
- **C. = B + tăng cường dữ liệu**: mỗi ảnh huấn luyện được đệm 4 điểm ảnh rồi cắt ngẫu nhiên 32 × 32 và lật ngang ngẫu nhiên [@shorten2019].
- **D. ResNet-8 nhỏ + tăng cường dữ liệu**: lớp tích chập đầu và ba tầng khối dư (16–32–64 kênh), giảm kích thước bằng tích chập bước 2 thay cho gộp [@he2016].

Mọi cấu hình huấn luyện {{v:ch3.cifar.epochs}} epoch với AdamW (tốc độ học cực đại 0,002, suy giảm trọng số 5·10⁻⁴), lịch OneCycle, lô 128 ảnh, giữ trọng số của epoch có độ chính xác kiểm định cao nhất. Số epoch bị giới hạn bởi ngân sách CPU (tổng {{v:ch3.cifar.total_min}} phút cho bốn cấu hình), nên kết quả thấp hơn mức 90–95% mà các mạng này đạt được khi huấn luyện hàng trăm epoch trên GPU; mục đích là so sánh tương đối giữa các thiết kế.

### 3.7.2. Kết quả

Bảng 3.10. Bốn cấu hình CNN trên CIFAR-10 (ĐCX: độ chính xác; AUC trung bình một-với-phần-còn-lại).
{{t:ch3.cifar}}

![Hình 3.8. Đường học trên CIFAR-10: độ chính xác huấn luyện (xanh) và kiểm định (cam) theo epoch của bốn cấu hình.](../../../figures/tieuluan/ch3_cnn/ch3_cifar_curves.png){w=16}

{{v:ch3.cifar.discussion}}

Ma trận nhầm lẫn của mô hình tốt nhất (Hình 3.9) cho thấy các lớp dễ nhất là {{v:ch3.cifar.best_classes}}, khó nhất là {{v:ch3.cifar.worst}}. Nhầm lẫn lớn nhất là {{v:ch3.cifar.top_confusion}}; riêng cặp mèo – chó có {{v:ch3.cifar.cat_dog}}. Đây là những cặp lớp có hình dạng, màu lông, tư thế giống nhau ở độ phân giải 32 × 32, trong khi các phương tiện (ô tô – xe tải, máy bay – tàu thủy) chủ yếu bị nhầm với nhau chứ hiếm khi nhầm sang động vật: mạng đã học được cấu trúc ngữ nghĩa ở mức "nhóm lớp".

![Hình 3.9. Ma trận nhầm lẫn trên 10.000 ảnh kiểm tra CIFAR-10 của mô hình tốt nhất (số ảnh; màu theo tỉ lệ trong mỗi hàng).](../../../figures/tieuluan/ch3_cnn/ch3_cifar_confusion.png){w=11}

### 3.7.3. Mạng học được gì: bộ lọc, bản đồ đặc trưng và mảnh ảnh kích hoạt mạnh nhất

Để trả lời câu hỏi "CNN học đặc trưng gì ở mỗi độ sâu", chương dùng ba kỹ thuật trên mô hình C, theo tinh thần nghiên cứu của Zeiler và Fergus [@zeiler2014visualizing]:

1. **Bộ lọc lớp đầu** (hàng đầu Hình 3.10): các bộ lọc 3 × 3 × 3 hiển thị như ảnh màu nhỏ. Chúng là các mẫu chuyển màu và chuyển sáng–tối theo một hướng, tức bộ dò **cạnh và màu**, giống tế bào đơn giản của Hubel và Wiesel.
2. **Bản đồ đặc trưng** của một ảnh con ngựa ở ba khối (ba hàng dưới Hình 3.10): ở khối 1 (16 × 16) còn nhận ra đường viền con ngựa; khối 2 (8 × 8) chỉ còn các vùng sáng ứng với từng phần cơ thể; khối 3 trừu tượng hơn, khó diễn giải bằng mắt nhưng phân biệt được lớp.
3. **Mảnh ảnh kích hoạt mạnh nhất** (Hình 3.11): với mỗi kênh, quét 10.000 ảnh kiểm tra, tìm vị trí kênh đó phản ứng mạnh nhất rồi cắt đúng vùng tiếp nhận tương ứng (6, 16, 32 điểm ảnh theo công thức 3.7).

![Hình 3.10. Hàng 1: ảnh vào và 8 bộ lọc của lớp tích chập đầu (mô hình C). Hàng 2–4: các bản đồ đặc trưng hoạt động mạnh nhất ở khối 1, 2, 3 cho cùng một ảnh.](../../../figures/tieuluan/ch3_cnn/ch3_cifar_featuremaps.png){w=16}

![Hình 3.11. Mỗi hàng là một khối của mạng, mỗi nhóm 6 mảnh là một kênh: các mảnh ảnh làm kênh đó kích hoạt mạnh nhất, cắt theo đúng vùng tiếp nhận.](../../../figures/tieuluan/ch3_cnn/ch3_cifar_top_patches.png){w=16}

Hình 3.11 cho thấy rõ tính phân cấp. Kênh ở khối 1 phản ứng với những mảnh 6 × 6 giống nhau về **màu hoặc hướng cạnh** bất kể chúng thuộc vật thể nào. Kênh ở khối 2 phản ứng với mảnh 16 × 16 có **họa tiết hoặc bộ phận** lặp lại (vân, góc, bánh xe, nền trời xanh với vật tối). Kênh ở khối 3, với vùng tiếp nhận phủ cả ảnh, gom những ảnh **cùng một lớp** hoặc cùng bố cục (cùng là xe, cùng là ngựa trên nền cỏ). Đặc trưng ở lớp sau là tổ hợp có trọng số của đặc trưng ở lớp trước, nên độ phức tạp tăng dần theo độ sâu.

### 3.7.4. Mạng nhìn vào đâu: Grad-CAM

**Grad-CAM** [@selvaraju2017gradcam] giải thích một dự đoán bằng bản đồ nhiệt trên ảnh. Với lớp c và các bản đồ đặc trưng A^k của lớp tích chập cuối, trọng số của mỗi kênh là gradient trung bình của điểm số lớp c theo kênh đó, và bản đồ nhiệt là tổ hợp có trọng số của các kênh:

$$ \alpha_k^{c} = \frac{1}{Z}\sum_{i,j}\frac{\partial y^{c}}{\partial A^{k}_{i,j}}, \qquad L^{c}_{\mathrm{Grad\text{-}CAM}} = \mathrm{ReLU}\left(\sum_k \alpha_k^{c} A^{k}\right) $$ (3.9)

Bản đồ 8 × 8 được phóng lên 32 × 32 và phủ lên ảnh (Hình 3.12). Với các ảnh đoán đúng với độ tin cậy cao, vùng nóng nằm trên chính vật thể (khuôn mặt con chó, thân tàu thủy, đầu và thân con ngựa, phần đầu xe) chứ không ở nền. Bốn ảnh còn lại (máy bay, chim, mèo, hươu) bị đoán sai với xác suất chỉ 23–51%: vùng nóng chỉ phủ một phần hẹp của vật thể (thân máy bay, phần dưới thân con hươu) hoặc lan sang nền, cho thấy mạng đang dựa vào một chi tiết cục bộ thay vì hình dạng toàn thể. Đây là công cụ quan trọng để kiểm tra mô hình có dựa vào đúng bằng chứng hay không, đặc biệt trong y tế (mục 3.8).

![Hình 3.12. Grad-CAM của mô hình C trên tám ảnh kiểm tra CIFAR-10: hàng trên là ảnh và lớp thật, hàng dưới là vùng mạng dựa vào để dự đoán (đỏ: ảnh hưởng mạnh) cùng lớp dự đoán và xác suất.](../../../figures/tieuluan/ch3_cnn/ch3_gradcam.png){w=16}

:::question 13
Why are CNNs effective for image classification? Explain how a CNN learns features at different levels, from basic patterns to complex structures. (Vì sao CNN hiệu quả cho phân loại ảnh? CNN học đặc trưng ở các mức khác nhau, từ mẫu cơ bản đến cấu trúc phức tạp, như thế nào?)
:::

:::answer
**Vì sao hiệu quả.** CNN mang sẵn ba giả định đúng với ảnh: (1) **kết nối cục bộ**: mẫu có ích (cạnh, góc, vân) nhỏ và cục bộ; (2) **dùng chung trọng số**: một mẫu có thể xuất hiện ở bất kỳ đâu nên một bộ lọc dùng cho mọi vị trí, số tham số không phụ thuộc kích thước ảnh; (3) **đồng biến với phép dịch** kèm **phép gộp** tạo bất biến cục bộ. Nhờ vậy CNN cần ít tham số, ít dữ liệu hơn MLP và tổng quát hóa tốt hơn. Bằng chứng trong chương (Bảng 3.9): trên Fashion-MNIST, CNN {{v:ch3.fm.small_params}} tham số đạt {{v:ch3.fm.small_acc}}, ngang MLP {{v:ch3.fm.mlp2_params}} tham số ({{v:ch3.fm.mlp2_acc}}); khi ảnh dịch 2 điểm ảnh, CNN giảm {{v:ch3.fm.small_drop2}}, MLP giảm {{v:ch3.fm.mlp2_drop2}}.

**Học đặc trưng phân cấp.** Các lớp được xếp chồng; lớp sau tổ hợp đầu ra của lớp trước và có **vùng tiếp nhận** rộng hơn (công thức 3.7: 6 → 16 → 32 điểm ảnh qua ba khối của mạng VGG trên CIFAR-10):
- **Lớp đầu**: bộ dò cạnh, chuyển màu theo hướng (bộ lọc 3 × 3 ở Hình 3.10).
- **Lớp giữa**: tổ hợp cạnh thành góc, vân, họa tiết, bộ phận (bánh xe, mắt, chân).
- **Lớp cuối**: tổ hợp bộ phận thành cấu trúc gần với cả vật thể và lớp.
Hình 3.11 kiểm chứng: kênh ở khối 1 phản ứng với mảnh 6 × 6 cùng màu/hướng cạnh bất kể vật thể; khối 2 với họa tiết, bộ phận; khối 3 gom các ảnh cùng lớp. Toàn bộ đặc trưng này **được học tự động** từ nhãn bằng lan truyền ngược, không cần thiết kế tay như SIFT, HOG trước đây.

**Thiết kế càng tốt, học càng hiệu quả.** Trên CIFAR-10 (Bảng 3.10), từ CNN nông ({{v:ch3.cifar.A.test}}) lên CNN sâu có BatchNorm, Dropout, tăng cường dữ liệu và ResNet, mô hình tốt nhất đạt {{v:ch3.cifar.best_acc}}. Grad-CAM (Hình 3.12) cho thấy mạng dựa vào chính vật thể để quyết định.
:::

## 3.8. Ứng dụng y tế: phân loại ảnh MedMNIST v2

### 3.8.1. Bối cảnh: bệnh võng mạc do tiểu đường

Bệnh võng mạc do tiểu đường (diabetic retinopathy – DR) là biến chứng vi mạch phổ biến của bệnh tiểu đường và là nguyên nhân hàng đầu gây mất thị lực ở người trong độ tuổi lao động; nó cũng là một nút biến chứng trong Knowledge Graph của Chương 5. Hướng dẫn của Hiệp hội Đái tháo đường Hoa Kỳ khuyến cáo khám đáy mắt định kỳ và chấp nhận các hệ thống trí tuệ nhân tạo đã được FDA cho phép làm phương án thay thế cho sàng lọc truyền thống [@ada2025retinopathy]. CNN là công nghệ nền của bước tiến này: Gulshan và cộng sự huấn luyện mạng Inception trên hơn 128 nghìn ảnh đáy mắt, đạt độ nhạy trên 96% và độ đặc hiệu trên 93% (ở ngưỡng ưu tiên độ nhạy) khi phát hiện DR cần chuyển tuyến [@gulshan2016dr]; IDx-DR là hệ thống chẩn đoán tự động đầu tiên được FDA cho phép (2018) sau thử nghiệm lâm sàng tại phòng khám tuyến cơ sở [@abramoff2018idx]; gần đây mô hình nền RETFound được tiền huấn luyện tự giám sát trên 1,6 triệu ảnh võng mạc [@zhou2023retfound]. Với ảnh da liễu, Esteva và cộng sự đạt mức ngang bác sĩ da liễu khi phân loại ung thư da [@esteva2017skin], và hướng biểu diễn hiệp phương sai trên đa tạp Riemann cho tổn thương da vẫn đang được nghiên cứu [@tran2026skinnet].

### 3.8.2. Dữ liệu

**MedMNIST v2** [@yang2023medmnist] là bộ chuẩn gồm 12 tập ảnh y tế 2D đã chuẩn hóa về cùng định dạng, chia sẵn train/val/test, kèm kết quả tham chiếu, nên kết quả của các nhóm khác nhau so sánh được với nhau. Chương dùng hai tập (Hình 3.13), tải trực tiếp tệp `.npz` chính thức từ Zenodo, kích thước 28 × 28 và 64 × 64:

- **RetinaMNIST**: {{v:ch3.med.retina_sizes}} ảnh đáy mắt (train / val / test) từ bộ DeepDRiD [@liu2022deepdrid], nhãn là mức độ DR theo thang 0–4 (không bệnh, nhẹ, trung bình, nặng, tăng sinh). Đây là bài toán **hồi quy thứ bậc** được đánh giá như phân loại 5 lớp; dữ liệu rất nhỏ và mất cân bằng (tập train: {{v:ch3.med.retina_counts}}). Mức 0 chiếm {{v:ch3.med.retina_major}} tập kiểm tra.
- **DermaMNIST**: {{v:ch3.med.derma_sizes}} ảnh soi da từ HAM10000 [@tschandl2018ham10000], 7 loại tổn thương; lớp nốt ruồi sắc tố chiếm {{v:ch3.med.derma_major}} tập kiểm tra.

![Hình 3.13. Ảnh mẫu 64 × 64: hàng trên là năm mức độ bệnh võng mạc tiểu đường (RetinaMNIST), hàng dưới là bảy loại tổn thương da (DermaMNIST).](../../../figures/tieuluan/ch3_cnn/ch3_medmnist_samples.png){w=16}

### 3.8.3. Học chuyển giao

Với vài nghìn ảnh, huấn luyện một mạng lớn từ đầu dễ quá khớp. **Học chuyển giao (transfer learning)** lấy một mạng đã học trên ImageNet (1,28 triệu ảnh), giữ lại phần trích xuất đặc trưng, thay lớp phân loại cuối bằng lớp mới đúng số lớp của bài toán, rồi huấn luyện tiếp (tinh chỉnh – fine-tuning) với tốc độ học nhỏ. Cơ sở của cách làm này chính là tính phân cấp ở mục 3.7: đặc trưng ở các lớp đầu (cạnh, màu, vân) có tính tổng quát và dùng lại được cho ảnh khác loại, còn các lớp sau càng chuyên biệt cho bài toán gốc [@yosinski2014]. Chương so sánh ba lựa chọn: CNN kiểu VGG nhỏ (72 nghìn tham số) học từ đầu, ResNet-18 học từ đầu và ResNet-18 khởi tạo từ ImageNet (11,2 triệu tham số), đều dùng AdamW, OneCycle, tăng cường dữ liệu (cắt ngẫu nhiên, lật ngang và dọc, hợp lý vì ảnh đáy mắt và ảnh da không có hướng cố định), chọn epoch theo **AUC trên tập kiểm định** và dừng sớm khi AUC không cải thiện sau 6–10 epoch. Với RetinaMNIST, mỗi cấu hình chạy 3 lần với ba seed khác nhau (trừ ResNet-18 học từ đầu, 1 lần) để thấy độ dao động.

### 3.8.4. Kết quả và đối chiếu với benchmark

Thước đo theo đúng bài báo MedMNIST v2: **ACC** (độ chính xác) và **AUC** trung bình một-với-phần-còn-lại trên các lớp. Bảng 3.11 nhắc lại kết quả công bố, Bảng 3.12 là kết quả của chương.

Bảng 3.11. Kết quả tham chiếu công bố trong bài báo MedMNIST v2 [@yang2023medmnist] (số trong ngoặc là kích thước ảnh vào).
{{t:ch3.med_bench}}

Bảng 3.12. Kết quả của chương trên tập kiểm tra chính thức (TB ± ĐLC qua các lần chạy với seed khác nhau).
{{t:ch3.med}}

{{v:ch3.med.discussion}}

![Hình 3.14. Ma trận nhầm lẫn trên 400 ảnh kiểm tra RetinaMNIST của mô hình dùng cho triển khai (mục 3.9): mô hình thiên về dự đoán mức 0 (lớp chiếm đa số), còn mức 1 gần như không được nhận ra.](../../../figures/tieuluan/ch3_cnn/ch3_retina_confusion.png){w=10}

Hình 3.14 cho thấy mô hình nhận ra khá tốt mức 0 nhưng bỏ sót phần lớn các mức bệnh nhẹ và nặng, đúng với việc mức 0 chiếm đa số trong dữ liệu huấn luyện. Hình 3.15 áp dụng Grad-CAM cho ảnh đáy mắt: với ảnh mức 1 và mức 3, vùng nóng tập trung quanh đĩa thị và vùng mạch máu lớn, còn với ảnh mức 4 một phần vùng nóng rơi ra ngoài võng mạc (nền đen), dấu hiệu mô hình có thể dựa vào đặc điểm chụp ảnh thay vì tổn thương. Vì ResNet-18 thu ảnh 64 × 64 xuống 4 × 4 ở tầng thứ ba, bản đồ nhiệt rất thô; nó chỉ cho biết mạng tập trung vào vùng võng mạc nào (gần đĩa thị, vùng hoàng điểm hay ngoại vi), không đủ chi tiết để chỉ ra từng vi phình mạch hay xuất huyết như ảnh đáy mắt độ phân giải gốc. Đây là một lý do các hệ thống lâm sàng làm việc với ảnh vài trăm tới hàng nghìn điểm ảnh.

![Hình 3.15. Grad-CAM của ResNet-18 trên năm ảnh đáy mắt kiểm tra (mỗi mức bệnh một ảnh): hàng trên là ảnh và mức thật, hàng dưới là vùng ảnh hưởng tới dự đoán.](../../../figures/tieuluan/ch3_cnn/ch3_retina_gradcam.png){w=15}

## 3.9. Quy trình phát triển ứng dụng phân loại ảnh dựa trên CNN

Một mô hình đạt độ chính xác tốt trong notebook mới là một phần của ứng dụng. Hình 3.16 tóm tắt chín bước từ dữ liệu tới sản phẩm; chương đi trọn các bước này với bài toán phân loại mức độ bệnh võng mạc (RetinaMNIST 64 × 64, ResNet-18 học chuyển giao), mã trong `experiments.run_pipeline` và `inference.py`.

![Hình 3.16. Quy trình phát triển ứng dụng phân loại ảnh dựa trên CNN, áp dụng cho bài toán sàng lọc bệnh võng mạc tiểu đường.](../../../figures/tieuluan/ch3_cnn/ch3_pipeline.png){w=16}

1. **Thu thập và gán nhãn.** Ảnh và nhãn cần đại diện cho nơi sẽ triển khai (loại máy chụp, quần thể bệnh nhân); nhãn y khoa do bác sĩ chấm, nên có sai lệch giữa người chấm. MedMNIST cung cấp nhãn gốc của DeepDRiD.
2. **Tiền xử lý.** Đưa mọi ảnh về cùng kích thước (64 × 64) và hệ màu RGB, đổi giá trị về [0, 1] rồi **chuẩn hóa** theo trung bình và độ lệch chuẩn từng kênh. Mạng học từ đầu dùng thống kê của tập train (không bao giờ tính trên tập kiểm tra để tránh rò rỉ thông tin); mạng học chuyển giao dùng đúng thống kê ImageNet mà nó được tiền huấn luyện. Các tham số này được **lưu cùng mô hình** (`retina_config.json`) để lúc suy luận xử lý ảnh mới giống hệt lúc huấn luyện.
3. **Chia dữ liệu.** Ba tập tách biệt: train để cập nhật trọng số, validation để chọn mô hình và siêu tham số, test chỉ dùng **một lần** ở cuối để báo cáo. Với dữ liệu y tế, cần chia theo **bệnh nhân** (hai mắt của một người không được nằm ở hai tập khác nhau); MedMNIST đã chia sẵn theo cách chia của bộ gốc.
4. **Tăng cường dữ liệu.** Biến đổi ngẫu nhiên chỉ áp dụng cho tập train, mỗi epoch mỗi ảnh khác đi một chút: cắt dịch, lật ngang và dọc; với ảnh y tế cần chọn phép biến đổi không làm đổi nhãn (không đổi màu mạnh vì màu của tổn thương mang thông tin).
5. **Huấn luyện.** ResNet-18 khởi tạo từ ImageNet, thay lớp cuối 5 lớp, AdamW tốc độ học cực đại 5·10⁻⁴, lô 64, lịch OneCycle; seed được chọn là seed có AUC kiểm định tốt nhất trong ba lần chạy của mục 3.8.
6. **Kiểm định và dừng sớm (early stopping).** Sau mỗi epoch tính AUC trên tập kiểm định, lưu trọng số tốt nhất; nếu sau 6 epoch liên tiếp không cải thiện thì dừng. Lần huấn luyện này đạt AUC kiểm định {{v:ch3.pipe.val_auc}} ở epoch {{v:ch3.pipe.best_epoch}}, {{v:ch3.pipe.stopped}}, mất {{v:ch3.pipe.train_min}} phút trên CPU.
7. **Đánh giá trên tập kiểm tra.** ACC = {{v:ch3.pipe.torch_acc}}, AUC = {{v:ch3.pipe.torch_auc}}; ma trận nhầm lẫn ở Hình 3.14. Với bài toán y tế cần báo cáo thêm độ nhạy theo từng mức bệnh và phân tích lỗi, không chỉ một con số trung bình.
8. **Xuất mô hình.** Mô hình được xuất sang định dạng trung gian **ONNX** [@onnx2026] ({{v:ch3.pipe.onnx_mb}} MB) bằng `torch.onnx.export`, cho phép số ảnh mỗi lô thay đổi. ONNX chạy bằng ONNX Runtime trên máy chủ, điện thoại hay trình duyệt mà không cần PyTorch; với Keras, định dạng tương ứng là SavedModel/`.keras` (chương lưu mô hình Fashion-MNIST theo định dạng này). Kiểm tra sau khi xuất: chạy toàn bộ 400 ảnh kiểm tra qua ONNX Runtime cho ACC = {{v:ch3.pipe.onnx_acc}}, AUC = {{v:ch3.pipe.onnx_auc}}, trùng với PyTorch; xác suất của hai bộ máy suy luận trùng nhau tới 4 chữ số thập phân trên ảnh minh họa.
9. **Suy luận và triển khai.** Lớp `RetinaClassifier` đóng gói đọc ảnh (PNG/JPG), đổi về RGB 64 × 64, chuẩn hóa, chạy mô hình và trả về mức bệnh kèm xác suất. Với một ảnh mới (ảnh mức "{{v:ch3.pipe.true}}" ghi ra tệp PNG rồi đọc lại như ảnh người dùng tải lên), mô hình dự đoán "{{v:ch3.pipe.pred}}" với xác suất {{v:ch3.pipe.pred_p}} (phân bố: {{v:ch3.pipe.proba}}). Thời gian suy luận trung vị qua 100 lần, tính cả đọc và tiền xử lý ảnh, là {{v:ch3.pipe.ms_onnx}} ms với ONNX Runtime (phân vị 95%: {{v:ch3.pipe.p95_onnx}} ms) và {{v:ch3.pipe.ms_torch}} ms với PyTorch, trên CPU 3 luồng. Ảnh minh họa là một ảnh chụp quá sáng và mờ nên mô hình dự đoán sai nhưng với độ tin cậy rất cao; điều này cho thấy xác suất đầu ra của mạng chưa được hiệu chỉnh và là lý do kết quả phải được bác sĩ kiểm tra.

Về triển khai, mô hình được đặt sau một dịch vụ web (ví dụ FastAPI) với điểm cuối nhận ảnh và trả JSON gồm mức bệnh, xác suất và bản đồ Grad-CAM để bác sĩ đối chiếu; với thời gian suy luận cỡ vài mili giây trên CPU, một máy chủ thông thường phục vụ được nhiều yêu cầu mỗi giây mà không cần GPU, hoặc chạy trực tiếp trên điện thoại bằng ONNX Runtime Mobile cho trạm khám xa. Sau khi triển khai cần **giám sát**: ghi lại phân bố xác suất đầu ra và chất lượng ảnh để phát hiện dịch chuyển dữ liệu (máy chụp mới, quần thể khác), thu thập ca bác sĩ sửa nhãn để huấn luyện lại định kỳ, quản lý phiên bản mô hình cùng tệp cấu hình. Một hệ thống chẩn đoán thực tế còn cần đánh giá lâm sàng tiền cứu và được cơ quan quản lý cho phép như trường hợp IDx-DR [@abramoff2018idx]; mô hình của chương chỉ phục vụ mục đích học tập.

:::question 14
Describe the process of developing a CNN-based image classification application. Explain image preprocessing, training, validation, inference, and deployment. (Mô tả quy trình phát triển ứng dụng phân loại ảnh dựa trên CNN: tiền xử lý, huấn luyện, kiểm định, suy luận và triển khai.)
:::

:::answer
**Quy trình (Hình 3.16)**, minh họa bằng ứng dụng phân loại mức độ bệnh võng mạc tiểu đường trên RetinaMNIST:

1. **Thu thập, gán nhãn và chia dữ liệu**: train (học trọng số), validation (chọn mô hình, siêu tham số, dừng sớm), test (chỉ dùng một lần để báo cáo). Ảnh y tế phải chia theo bệnh nhân để tránh rò rỉ. RetinaMNIST: {{v:ch3.med.retina_sizes}} ảnh.
2. **Tiền xử lý**: đưa ảnh về cùng kích thước (64 × 64), cùng hệ màu, đổi về [0, 1] và chuẩn hóa từng kênh (thống kê tập train, hoặc thống kê ImageNet khi học chuyển giao). Tham số tiền xử lý được lưu cùng mô hình để suy luận làm giống hệt.
3. **Tăng cường dữ liệu** chỉ trên tập train: cắt dịch, lật ngẫu nhiên, giúp giảm quá khớp.
4. **Huấn luyện**: chọn kiến trúc (ở đây ResNet-18 khởi tạo từ ImageNet, thay lớp cuối 5 lớp – học chuyển giao), hàm mất mát entropy chéo, bộ tối ưu AdamW, lịch tốc độ học OneCycle, mini-batch 64.
5. **Kiểm định**: sau mỗi epoch đo AUC trên tập validation, giữ trọng số tốt nhất, **dừng sớm** khi 6 epoch không cải thiện (đạt AUC kiểm định {{v:ch3.pipe.val_auc}} ở epoch {{v:ch3.pipe.best_epoch}}). Cuối cùng đánh giá một lần trên test: ACC {{v:ch3.pipe.torch_acc}}, AUC {{v:ch3.pipe.torch_auc}}, kèm ma trận nhầm lẫn (Hình 3.14).
6. **Xuất mô hình**: ONNX ({{v:ch3.pipe.onnx_mb}} MB), hoặc TorchScript/SavedModel; kiểm tra lại toàn bộ tập test sau khi xuất cho cùng kết quả (AUC {{v:ch3.pipe.onnx_auc}}).
7. **Suy luận**: ảnh mới → đọc, đổi RGB, thu về 64 × 64 → chuẩn hóa → mô hình → softmax → mức bệnh và xác suất. Ảnh minh họa mức "{{v:ch3.pipe.true}}" được dự đoán "{{v:ch3.pipe.pred}}" ({{v:ch3.pipe.pred_p}}); thời gian trung vị {{v:ch3.pipe.ms_onnx}} ms mỗi ảnh trên CPU bằng ONNX Runtime.
8. **Triển khai và giám sát**: đóng gói sau API web (nhận ảnh, trả JSON kèm Grad-CAM để bác sĩ kiểm tra) hoặc chạy trên thiết bị di động; theo dõi phân bố dữ liệu đầu vào, thu thập ca bị sửa nhãn để huấn luyện lại, quản lý phiên bản. Ứng dụng y tế đưa vào sử dụng còn cần thẩm định lâm sàng và phê duyệt của cơ quan quản lý.
:::

## 3.10. Giới hạn

- Ngân sách tính toán là CPU 3 luồng, nên số epoch trên CIFAR-10 ({{v:ch3.cifar.epochs}}) và độ rộng mạng nhỏ hơn nhiều so với thực hành chuẩn trên GPU; độ chính xác tuyệt đối vì thế thấp hơn mức công bố của các kiến trúc đầy đủ, chỉ nên đọc các so sánh tương đối.
- Mỗi cấu hình CIFAR-10 và DermaMNIST chỉ chạy một lần; chênh lệch dưới khoảng một điểm phần trăm giữa các cấu hình có thể nằm trong dao động ngẫu nhiên.
- RetinaMNIST chỉ có 400 ảnh kiểm tra, sai số chuẩn của ACC vào khoảng {{v:ch3.med.acc_se}}; chênh lệch giữa các mô hình ở Bảng 3.12 phần lớn nằm trong độ dao động giữa các seed. Ảnh 28 × 28 hoặc 64 × 64 đã mất các tổn thương nhỏ mà bác sĩ dựa vào để chấm mức bệnh.
- Bài toán thứ bậc của RetinaMNIST được xử lý như phân loại thường; các hàm mất mát thứ bậc hoặc hồi quy có thể phù hợp hơn với bản chất nhãn.
- Thời gian huấn luyện và suy luận đo trên máy dùng chung với các tiến trình khác, chỉ có ý nghĩa so sánh tương đối.

## 3.11. Tiểu kết chương

Chương đã trình bày CNN từ nguyên lý tới ứng dụng. Về lý thuyết: kết nối cục bộ, dùng chung trọng số và phép gộp giúp CNN hiệu quả với ảnh; phép tích chập được định nghĩa và tính tay, các siêu tham số kích thước bộ lọc, bước, đệm, số bộ lọc được lượng hóa bằng công thức kích thước đầu ra, số tham số và vùng tiếp nhận. Về thực nghiệm: CNN sáu lớp tự viết bằng NumPy cho gradient trùng PyTorch và độ chính xác tương đương Keras, PyTorch trên ba bộ ảnh; CNN {{v:ch3.fm.small_params}} tham số ngang MLP lớn gấp {{v:ch3.fm.ratio_mlp2_small}} lần và bền hơn với dịch chuyển; trên CIFAR-10, BatchNorm, Dropout, tăng cường dữ liệu và khối dư nâng độ chính xác lên {{v:ch3.cifar.best_acc}}, trực quan hóa bộ lọc, mảnh ảnh kích hoạt mạnh nhất và Grad-CAM cho thấy đặc trưng đi từ cạnh, màu tới họa tiết, bộ phận rồi tới vật thể. Trên ảnh y tế, mô hình phân loại mức độ bệnh võng mạc tiểu đường đạt kết quả ngang các kết quả tham chiếu của MedMNIST v2, học chuyển giao từ ImageNet giúp ích rõ nhất trên DermaMNIST, và quy trình triển khai được thực hiện trọn vẹn tới mô hình ONNX suy luận cỡ vài mili giây trên CPU. Chương 4 chuyển từ dữ liệu không gian sang dữ liệu chuỗi thời gian với RNN và LSTM.
