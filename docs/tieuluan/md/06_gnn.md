# CHƯƠNG 6. HỌC SÂU TRÊN ĐỒ THỊ (GRAPH NEURAL NETWORK)

## 6.1. Mở đầu

Chương 5 khai thác Knowledge Graph tiểu đường trên Neo4j bằng **truy vấn tường minh**: người viết Cypher phải biết trước cần đi theo cạnh nào. Cách làm này chính xác và giải thích được, nhưng không tự **học** được quy luật ẩn trong cấu trúc đồ thị, ví dụ "bài báo được nhiều bài về thai kỳ trích dẫn thì nhiều khả năng cũng bàn về thai kỳ". Các chương học sâu trước học từ dữ liệu có cấu trúc **đều đặn** (ảnh là lưới điểm ảnh, chuỗi giá là dãy có thứ tự); đồ thị không có cấu trúc như vậy. **Mạng nơ-ron đồ thị (Graph Neural Network, GNN)** là họ mô hình học sâu thiết kế riêng cho dữ liệu đồ thị [@wu2021gnnsurvey; @hamilton2020grl].

Chương này trình bày GNN từ nền tảng (ma trận kề, truyền thông điệp) tới ba kiến trúc GCN, GraphSAGE, GAT, rồi kiểm chứng trên **chính dữ liệu của Chương 5**: đồ thị trích dẫn {{v:ch6.nodes}} bài báo PubMed 2024–2026 lấy ra khỏi Neo4j bằng Cypher, với hai bài toán:

1. **Phân loại nút (node classification)**: đoán chủ đề bài báo (típ 1, típ 2, thai kỳ, tiền tiểu đường) từ vector văn bản và cạnh trích dẫn, so sánh MLP (chỉ đọc văn bản) với GCN, GraphSAGE, GAT và phân tích **khi nào cạnh trích dẫn thực sự giúp**.
2. **Dự đoán liên kết (link prediction)**: cho hai bài báo, đoán xem giữa chúng có trích dẫn hay không.

Một đồ thị thứ hai, PrimeKG quanh bệnh tiểu đường, được dùng để kiểm tra kết luận trên dữ liệu khác (mục 6.9).

Mọi mô hình được cài bằng PyTorch thuần [@paszke2019], không dùng thư viện GNN dựng sẵn, để từng phép tính trong công thức đều thấy được trong mã nguồn (`tieuluan/ch6_gnn/`); toàn bộ thực nghiệm chạy trên CPU 3 luồng trong khoảng {{v:ch6.time_total}} phút.

## 6.2. Đồ thị và ma trận kề

### 6.2.1. Các khái niệm cơ bản

Một **đồ thị** G = (V, E) gồm tập nút V (|V| = n) và tập cạnh E. Mỗi nút v mang một **vector đặc trưng** x_v ∈ ℝ^d; xếp thành hàng ta được **ma trận đặc trưng** X ∈ ℝ^{n×d}. Cấu trúc đồ thị được mã hóa bằng **ma trận kề (adjacency matrix)** A ∈ {0,1}^{n×n}:

$$ A_{uv} = 1 \ \mathrm{nếu}\ (u,v) \in E, \qquad A_{uv} = 0 \ \mathrm{trường\ hợp\ còn\ lại} $$ (6.1)

Với đồ thị vô hướng, A đối xứng. **Bậc** của nút v là d_v = Σ_u A_vu, **ma trận bậc** D là ma trận đường chéo chứa các d_v, tập láng giềng là N(v) = {u : A_vu = 1}. Phần tử (A^k)_uv đếm số đường đi độ dài k từ u tới v, nên nhân A^k với X là gom thông tin từ các nút cách k bước. **Ma trận Laplace** L = D − A cho xᵀLx = Σ_{(u,v)∈E} (x_u − x_v)², đại lượng đo mức "gồ ghề" của tín hiệu x trên đồ thị. Đồ thị thực tế rất **thưa**, nên A được lưu dạng ma trận thưa (COO hoặc CSR) và phép nhân A·X tốn thời gian tỉ lệ với số cạnh thay vì n².

Đồ thị trong Neo4j có nhiều loại nút và cạnh. Để đưa vào GNN, ta **chiếu** nó thành một đồ thị đồng nhất: chọn một loại nút (`:Article`), một loại cạnh (`CITES`), một thuộc tính làm đặc trưng (`embedding`) và một quan hệ làm nhãn (`ABOUT`).

### 6.2.2. Đồ thị trích dẫn lấy ra từ Neo4j

Dữ liệu được trích từ KG của Chương 5 bằng hai câu Cypher chỉ đọc (tệp `tieuluan/ch6_gnn/data.py`). Câu thứ nhất lấy mỗi bài báo, năm xuất bản, chủ đề qua cạnh `ABOUT` và các từ khóa MeSH chủ đề mà bài được gắn (dùng để phát hiện bài nhiều nhãn ở mục 6.5.1):

```
MATCH (a:Article)-[:ABOUT]->(d:Disease)
RETURN a.id AS id, a.year AS year, d.id AS topic,
       [(a)-[:TAGGED_WITH]->(m:MeshTerm) WHERE m.name IN $topic_mesh | m.name] AS topic_mesh
ORDER BY id
```

Câu thứ hai lấy mọi cạnh trích dẫn giữa hai bài trong tập:

```
MATCH (a:Article)-[:CITES]->(b:Article)
RETURN a.id AS src, b.id AS dst
```

Đặc trưng của mỗi nút là vector MiniLM 384 chiều của tiêu đề và tóm tắt, chính là thuộc tính `embedding` mà Chương 5 đã ghi lên nút `:Document` cho chỉ mục vector [@reimers2019sbert; @wang2020minilm]. Neo4j trả về {{v:ch6.raw_cites}} cạnh `CITES`, trong đó {{v:ch6.self_cites}} cạnh tự trỏ (bài "trích dẫn chính nó", lỗi của dữ liệu trích dẫn nguồn) bị loại, còn {{v:ch6.cites}} cạnh có hướng. Vì một bài vừa chịu ảnh hưởng của bài nó trích dẫn vừa liên quan tới bài trích dẫn nó, chương dùng đồ thị **vô hướng** gồm {{v:ch6.undirected}} cặp (Hình 6.1).

![Hình 6.1. Lân cận hai bước của một bài báo trong đồ thị trích dẫn lấy từ Neo4j; màu nút là chủ đề (cạnh ABOUT). Các bài nối với nhau phần lớn cùng chủ đề, nhưng vẫn có cạnh nối khác chủ đề.](../../../figures/tieuluan/ch6_gnn/ch6_ego.png){w=9.5}

### 6.2.3. Hai đồ thị của chương

Bảng 6.1. Hai đồ thị dùng trong chương, đều lấy từ KG của Chương 5.
| Đồ thị | Liên kết | Kích cỡ | Nút và đặc trưng | Bài toán, đầu ra |
|---|---|---|---|---|
| Trích dẫn PubMed 2024–2026 [@hutchins2019icite] | [pubmed.ncbi.nlm.nih.gov](https://pubmed.ncbi.nlm.nih.gov/) | {{v:ch6.nodes}} nút, {{v:ch6.raw_cites}} cặp trích dẫn | bài báo; vector văn bản 384 chiều | phân loại chủ đề (4 lớp); dự đoán trích dẫn |
| PrimeKG quanh bệnh tiểu đường [@chandak2023primekg] | [dataverse.harvard.edu](https://doi.org/10.7910/DVN/IXA7BM) | {{v:d5.pk_nodes}} nút, {{v:deep6.pk.edges}} cặp nút có cạnh | {{v:d5.pk_types}}; không có đặc trưng số | dự đoán cạnh bị giấu |

Mẫu của hai nguồn ở Bảng 5.7, phân bố quan hệ và chủ đề ở Hình 5.4. **Nhận xét.** Hai đồ thị khác nhau ở điểm quyết định: nút PubMed có vector văn bản giàu thông tin nhưng đồ thị rất thưa; nút PrimeKG chỉ có tên và loại, nên mọi thông tin nằm ở cấu trúc. Cả hai đều có đuôi dài: vài nút trung tâm có rất nhiều cạnh, đa số chỉ có một hai cạnh.

## 6.3. Vì sao CNN và RNN không áp dụng trực tiếp cho đồ thị

CNN (Chương 3) giả định dữ liệu nằm trên **lưới đều**, mỗi điểm có cùng số láng giềng ở cùng vị trí tương đối, nhờ đó một bộ lọc 3×3 trượt khắp ảnh với trọng số dùng chung. RNN (Chương 4) giả định dữ liệu là **dãy có thứ tự**. Đồ thị vi phạm cả hai: số láng giềng thay đổi (trong đồ thị của chương, từ 0 tới {{v:ch6.max_degree}}); láng giềng là một **tập hợp**, không có "láng giềng bên trái" hay "láng giềng thứ nhất"; khoảng cách là số bước trên đồ thị chứ không phải tọa độ.

Hệ quả toán học quan trọng nhất là yêu cầu **đẳng biến hoán vị (permutation equivariance)**. Đánh số lại nút bằng ma trận hoán vị P biến dữ liệu thành (PX, PAPᵀ) nhưng vẫn là cùng một đồ thị, nên mô hình f trên nút phải thỏa

$$ f(PX,\, PAP^\top) = P\, f(X, A) $$ (6.2)

tức đánh số lại nút thì kết quả chỉ đổi thứ tự theo [@bronstein2021gdl]. Trải ma trận kề thành vector rồi đưa vào MLP vi phạm (6.2) và cần số tham số tăng theo n²; xếp láng giềng thành dãy cho RNN thì kết quả phụ thuộc thứ tự xếp. GNN giải quyết bằng các phép gộp **không phụ thuộc thứ tự** (tổng, trung bình, cực đại, tổng có trọng số chú ý) trên tập láng giềng, với trọng số dùng chung cho mọi nút. Có thể xem GNN là tổng quát hóa của CNN: ảnh là một đồ thị lưới đặc biệt, và phép tích chập là truyền thông điệp trên lưới đó.

## 6.4. Truyền thông điệp và các kiến trúc GNN

### 6.4.1. Khung truyền thông điệp

Gilmer và cộng sự thống nhất phần lớn GNN dưới khung **mạng nơ-ron truyền thông điệp (Message Passing Neural Network, MPNN)** [@gilmer2017mpnn]. Mỗi nút giữ vector trạng thái h_v^{(l)} ở lớp l, khởi đầu h_v^{(0)} = x_v. Một lớp GNN gồm ba bước (Hình 6.2):

$$ m_{u\to v}^{(l)} = \phi^{(l)}\left(h_v^{(l)}, h_u^{(l)}, e_{uv}\right),\quad a_v^{(l)} = \bigoplus_{u \in N(v)} m_{u\to v}^{(l)},\quad h_v^{(l+1)} = \psi^{(l)}\left(h_v^{(l)}, a_v^{(l)}\right) $$ (6.3)

trong đó φ tạo **thông điệp** từ láng giềng u gửi tới v, ⊕ là phép **gộp** không phụ thuộc thứ tự, ψ là hàm **cập nhật**; φ và ψ là các mạng nhỏ có trọng số dùng chung. Sau K lớp, h_v^{(K)} chứa thông tin từ mọi nút cách v tối đa K bước (**trường tiếp nhận** K bước, tương tự CNN). Biểu diễn cuối dùng cho nhiệm vụ cấp nút (phân loại nút), cấp cạnh (dự đoán liên kết từ cặp h_u, h_v) hoặc cấp đồ thị (gộp mọi h_v). Thí nghiệm của chương theo chế độ **transductive**: toàn bộ đồ thị có mặt khi huấn luyện, chỉ nhãn của nút test bị giấu.

![Hình 6.2. Một lớp truyền thông điệp: láng giềng gửi thông điệp, nút v gộp bằng một phép không phụ thuộc thứ tự rồi cập nhật trạng thái. GCN, GraphSAGE, GAT khác nhau chủ yếu ở phép gộp.](../../../figures/tieuluan/ch6_gnn/ch6_message.png){w=13}

### 6.4.2. Graph Convolutional Network (GCN)

Kipf và Welling đề xuất GCN từ phép xấp xỉ bậc nhất của tích chập phổ trên đồ thị [@kipf2017gcn]:

$$ H^{(l+1)} = \sigma\!\left(\hat{A}\, H^{(l)} W^{(l)}\right), \qquad \hat{A} = \tilde{D}^{-1/2}\, (A + I)\, \tilde{D}^{-1/2} $$ (6.4)

với A + I thêm **tự nối** để nút giữ thông tin của chính nó, D̃ là ma trận bậc của A + I, W^{(l)} là trọng số học được dùng chung, σ là ReLU. Viết cho từng nút:

$$ h_v^{(l+1)} = \sigma\left( \sum_{u \in N(v) \cup \{v\}} \frac{1}{\sqrt{\tilde d_u \tilde d_v}}\, W^{(l)\top} h_u^{(l)} \right) $$ (6.5)

Mỗi nút lấy **trung bình có trọng số** của chính nó và láng giềng. Hệ số 1/√(d̃_u d̃_v) giữ trị riêng của Â trong [−1, 1] để nhân nhiều lần không bùng nổ, và giảm ảnh hưởng của nút bậc lớn (trong đồ thị của chương, một bài được trích tới {{v:ch6.max_in}} lần). Mô hình hai lớp dùng trong chương là

$$ Z = \mathrm{softmax}\!\left(\hat{A}\; \mathrm{ReLU}\!\left(\hat{A} X W^{(0)}\right) W^{(1)}\right) $$ (6.6)

Â được tính một lần và lưu dạng thưa CSR; mất mát entropy chéo chỉ tính trên nút train có nhãn, nhưng phép nhân Â cho thông tin từ **mọi** nút, kể cả nút không nhãn, chảy vào biểu diễn (học bán giám sát).

### 6.4.3. GraphSAGE

Hamilton và cộng sự đề xuất GraphSAGE để học **hàm gộp** dùng được cho cả nút mới (inductive) [@hamilton2017sage]:

$$ h_v^{(l+1)} = \sigma\left( W_{\mathrm{self}}^{(l)}\, h_v^{(l)} + W_{\mathrm{neigh}}^{(l)} \cdot \frac{1}{|N(v)|}\sum_{u \in N(v)} h_u^{(l)} \right) $$ (6.7)

Khác biệt chính so với GCN: thông tin của **chính nút** và của **láng giềng** đi qua hai ma trận riêng, nên mô hình tự học nên tin vào bản thân hay láng giềng bao nhiêu, trong khi GCN trộn cả hai bằng cùng một W. Bản gốc còn **lấy mẫu** số láng giềng cố định để huấn luyện theo lô trên đồ thị rất lớn; đồ thị của chương nhỏ nên dùng đủ láng giềng.

### 6.4.4. Graph Attention Network (GAT)

Veličković và cộng sự dùng **cơ chế chú ý** để mô hình tự học trọng số cho từng láng giềng [@velickovic2018gat]:

$$ e_{vu} = \mathrm{LeakyReLU}\left(\mathbf{a}^\top [\, W h_v \,\Vert\, W h_u \,]\right),\qquad \alpha_{vu} = \frac{\exp(e_{vu})}{\sum_{k \in N(v)\cup\{v\}} \exp(e_{vk})} $$ (6.8)

$$ h_v^{(l+1)} = \sigma\left(\sum_{u \in N(v)\cup\{v\}} \alpha_{vu}\, W h_u\right) $$ (6.9)

trong đó ‖ là phép nối vector, **a** là vector tham số, softmax chạy trên láng giềng của v. GAT dùng nhiều đầu chú ý độc lập rồi nối kết quả (chương dùng 4 đầu ở lớp ẩn); softmax theo từng nút đích được cài bằng phép `scatter` trên danh sách cạnh.

Bảng 6.2. So sánh GCN, GraphSAGE và GAT.
| Tiêu chí | GCN | GraphSAGE (mean) | GAT |
|---|---|---|---|
| Phép gộp láng giềng | trọng số cố định 1/√(d_u d_v) | trung bình đều | trọng số chú ý α_vu học được |
| Tách bản thân / láng giềng | không (cùng W) | có (W_self, W_neigh) | không (α_vv học được) |
| Nút mới (inductive) | hạn chế | tốt | tốt |
| Chi phí mỗi lớp (m cạnh, d chiều) | O(m·d) | O(m·d) | O(m·d·số đầu) |

Về lý thuyết, GNN truyền thông điệp không phân biệt cấu trúc mạnh hơn phép kiểm tra Weisfeiler–Lehman, và phép gộp tổng (GIN) mạnh hơn trung bình [@xu2019gin]; về thực nghiệm, GCN, GraphSAGE, GAT chỉnh tham số cẩn thận vẫn ngang các kiến trúc mới hơn trong phân loại nút [@luo2024classicgnn].

## 6.5. Thiết kế thực nghiệm

### 6.5.1. Nhãn, bài nhiều chủ đề và hai cách chia

Nhãn của một bài là bệnh mà cạnh `ABOUT` trỏ tới. Khi dựng KG, bài được tìm theo bốn truy vấn MeSH chủ đề chính và bài khớp nhiều truy vấn được gán chủ đề hiếm hơn, nên có những bài thực chất thuộc nhiều chủ đề. Để tránh nhãn nhiễu, chương chỉ giữ làm nút **có nhãn** những bài gắn **đúng một** trong bốn từ khóa MeSH chủ đề và từ khóa đó trùng với `ABOUT`: được {{v:ch6.single}} bài. {{v:ch6.multi}} bài nhiều chủ đề và {{v:ch6.no_mesh}} bài không có từ khóa chủ đề bị loại khỏi tập có nhãn nhưng **vẫn nằm trong đồ thị** như nút không nhãn.

Bảng 6.3. Số bài theo chủ đề và năm xuất bản (bài một nhãn).
{{t:ch6.topics}}

Gần như mọi bài típ 2 đều xuất bản năm 2026, vì Chương 5 chỉ lấy 8.000 bài típ 2 **mới nhất** (trên khoảng 24,5 nghìn bài), còn ba chủ đề kia được lấy hết. Do thiên lệch chọn mẫu này, chương dùng hai cách chia:

- **Ngẫu nhiên, bốn chủ đề**: chia phân tầng 60/20/20, lặp 3 hạt ngẫu nhiên (mỗi hạt một cách chia). Đây là cách chia chuẩn của các bộ dữ liệu trích dẫn [@kipf2017gcn], nhưng lạc quan vì train và test cùng thời kỳ.
- **Theo năm, ba chủ đề**: train là bài tới hết 2024, val là 2025, test từ 2026; học trên quá khứ, kiểm tra trên tương lai. Típ 2 bị loại khỏi tập có nhãn (vẫn ở trong đồ thị); 3 lần chạy chỉ khác hạt khởi tạo.

Bảng 6.4. Kích thước các tập.
{{t:ch6.splits}}

### 6.5.2. Đồ thị thưa, nhiều bài cô lập, độ thuần nhất cao

Đồ thị rất thưa: mật độ {{v:ch6.density}}, bậc trung bình {{v:ch6.mean_degree}}, bậc trung vị {{v:ch6.median_degree}}. Có {{v:ch6.isolated}} bài ({{v:ch6.isolated_pct}}) **cô lập**, không trích dẫn và không được bài nào trong tập trích dẫn, vì tập chỉ gồm ba năm gần đây còn phần lớn tài liệu tham khảo của một bài là công trình cũ hơn. Đồ thị có {{v:ch6.components}} thành phần liên thông, lớn nhất gồm {{v:ch6.giant}} bài ({{v:ch6.giant_pct}}). Phân bố bậc (Hình 6.3) có **đuôi dài** điển hình của mạng trích dẫn.

![Hình 6.3. Phân bố bậc của đồ thị trích dẫn trên thang log–log (bỏ các bài bậc 0).](../../../figures/tieuluan/ch6_gnn/ch6_degree.png){w=10}

GNN dựa trên giả định **thuần nhất (homophily)**: các nút nối nhau thường giống nhau [@mcpherson2001homophily]. Chương đo **độ thuần nhất cạnh**, tỉ lệ cạnh nối hai bài cùng chủ đề trong số cạnh có nhãn ở cả hai đầu, so với mức ngẫu nhiên h₀ (p_k là tỉ lệ lớp k):

$$ h = \frac{|\{(u,v) \in E : y_u = y_v\}|}{|E_{\mathrm{có\ nhãn}}|}, \qquad h_0 = \sum_k p_k^2 $$ (6.10)

Bảng 6.5. Độ thuần nhất cạnh của đồ thị trích dẫn.
{{t:ch6.homophily}}

Độ thuần nhất rất cao: h = {{v:ch6.h.random4}} so với mức ngẫu nhiên {{v:ch6.chance.random4}} (bốn chủ đề) và {{v:ch6.h.temporal3}} so với {{v:ch6.chance.temporal3}} (ba chủ đề). Nhưng nó **không đều giữa các lớp**: bài típ 1 và thai kỳ gần như chỉ nối với bài cùng chủ đề ({{v:ch6.h.random4.type1}}, {{v:ch6.h.random4.gest}}), còn với típ 2 và tiền tiểu đường tỉ lệ này chỉ là {{v:ch6.h.random4.type2}} và {{v:ch6.h.random4.pre}}: hai chủ đề trích dẫn lẫn nhau rất nhiều, hợp lý vì tiền tiểu đường là giai đoạn trước của típ 2. GNN kiểu GCN hoạt động tốt khi h cao và có thể kém MLP khi h thấp [@zhu2020heterophily; @platonov2023heterophily]; chi tiết theo lớp này giải thích phần lớn kết quả ở mục 6.6.

### 6.5.3. Mô hình và cách huấn luyện

Sáu phương pháp được so sánh: **lan truyền nhãn** [@zhou2004lp] (Y ← 0,9·ÂY + 0,1·Y₀, 50 vòng, chỉ dùng cạnh); **MLP** 384 → 128 → số lớp (chỉ dùng văn bản); **GCN**, **GraphSAGE** (2 lớp, 128 chiều ẩn) và **GAT** (2 lớp, 4 đầu × 32 chiều); và **GCN trên cạnh xáo trộn** (cạnh được nối lại ngẫu nhiên, giữ số cạnh) làm đối chứng, để biết GCN dựa vào ý nghĩa của trích dẫn hay chỉ vào phép làm trơn. Mọi mô hình học sâu huấn luyện toàn đồ thị trong một lô bằng Adam [@kingma2015adam] (tốc độ học 0,01, weight decay 5·10⁻⁴, dropout 0,5 ở lớp ẩn), entropy chéo có trọng số nghịch với tần suất lớp, tối đa 150 vòng, dừng sớm khi macro-F1 trên val không tăng sau 25 vòng; tập test chỉ chấm một lần. Thước đo chính là **macro-F1** (trung bình F1 các lớp, không bị lớp đông chi phối).

## 6.6. Kết quả phân loại chủ đề bài báo

### 6.6.1. Kết quả tổng hợp

Bảng 6.6. Kết quả trên tập test (trung bình ± độ lệch chuẩn qua 3 lần chạy).
{{t:ch6.node}}

![Hình 6.4. Macro-F1 trên tập test, hai cách chia; vạch đen là độ lệch chuẩn qua 3 lần chạy. Trục tung không bắt đầu từ 0.](../../../figures/tieuluan/ch6_gnn/ch6_results.png){w=14}

**(1) Văn bản là nguồn thông tin chính.** Chỉ với vector văn bản, MLP đạt macro-F1 {{v:ch6.random4.mlp.f1}} (chia ngẫu nhiên) và {{v:ch6.temporal3.mlp.f1}} (chia theo năm). Lan truyền nhãn, chỉ dùng cạnh, thấp hơn nhiều ({{v:ch6.random4.lp.f1}} và {{v:ch6.temporal3.lp.f1}}), chủ yếu vì {{v:ch6.isotest.random4}} và {{v:ch6.isotest.temporal3}} số bài test là bài cô lập. Kiểm tra trên tương lai không kém chia ngẫu nhiên vì cách chia này không có cặp khó típ 2 – tiền tiểu đường.

**(2) Không phải GNN nào cũng hơn MLP.** Chỉ **GraphSAGE** vượt MLP ở cả hai cách chia ({{v:ch6.random4.sage.f1}} so với {{v:ch6.random4.mlp.f1}}; {{v:ch6.temporal3.sage.f1}} so với {{v:ch6.temporal3.mlp.f1}}). GCN ({{v:ch6.random4.gcn.f1}}) và GAT ({{v:ch6.random4.gat.f1}}) **thấp hơn** MLP khi chia ngẫu nhiên; khi chia theo năm, mọi mô hình có văn bản nằm trong khoảng 0,01 quanh nhau. Kết quả này trái với kỳ vọng "thêm cấu trúc đồ thị thì tốt hơn" và được phân tích ở mục 6.6.2.

**(3) Ý nghĩa của cạnh là yếu tố quyết định.** Với cạnh xáo trộn, GCN tụt xuống {{v:ch6.random4.shuf.f1}} và {{v:ch6.temporal3.shuf.f1}}, thấp hơn MLP gần 0,2: trộn vector của mỗi bài với bài không liên quan làm mất thông tin. GCN dựa vào **nội dung trích dẫn**, không phải được lợi nhờ một phép làm trơn bất kỳ.

### 6.6.2. Khi nào cạnh trích dẫn giúp

Phép tách quan trọng nhất là chia bài test thành bài **cô lập** và bài **có cạnh** (Hình 6.5). Với bài cô lập, Â chỉ còn tự nối nên GCN suy biến thành MLP.

![Hình 6.5. Accuracy riêng cho bài cô lập và bài có cạnh trích dẫn (trung bình 3 lần chạy).](../../../figures/tieuluan/ch6_gnn/ch6_subgroup.png){w=14}

- **Bài cô lập: cạnh không giúp được gì.** Mọi mô hình có văn bản cho accuracy gần như nhau ({{v:ch6.random4.mlp.iso}}–{{v:ch6.random4.sage.iso}} khi chia ngẫu nhiên), còn lan truyền nhãn chỉ đạt {{v:ch6.random4.lp.iso}} và {{v:ch6.temporal3.lp.iso}}, gần như đoán lớp đông nhất. Không có cạnh thì không có thông điệp.
- **Bài có cạnh: cấu trúc mang thông tin mạnh.** Chỉ dùng cạnh, lan truyền nhãn đã đạt {{v:ch6.random4.lp.conn}} và {{v:ch6.temporal3.lp.conn}}. Kết hợp văn bản và cạnh, GraphSAGE cao nhất ({{v:ch6.random4.sage.conn}} và {{v:ch6.temporal3.sage.conn}}, so với {{v:ch6.random4.mlp.conn}} và {{v:ch6.temporal3.mlp.conn}} của MLP).
- **GCN và GAT thua MLP ngay trên bài có cạnh** ({{v:ch6.random4.gcn.conn}} và {{v:ch6.random4.gat.conn}} so với {{v:ch6.random4.mlp.conn}}). Bảng 6.7 cho thấy phần hụt tập trung ở **tiền tiểu đường** (F1 {{v:ch6.pc.mlp.pre}} của MLP còn {{v:ch6.pc.gcn.pre}} với GCN, {{v:ch6.pc.gat.pre}} với GAT) và **típ 2**, đúng hai lớp có độ thuần nhất thấp nhất. Theo (6.5), GCN chỉ dành cho chính nút trọng số khoảng 1/d̃_v; một bài tiền tiểu đường trích dẫn chủ yếu bài típ 2 vì thế bị kéo về phía típ 2. GAT về nguyên tắc có thể học cách giảm trọng số láng giềng khác chủ đề nhưng ở đây chưa học được. GraphSAGE tách W_self và W_neigh (6.7) nên vẫn tin vào văn bản của chính bài khi láng giềng "nói khác": F1 tiền tiểu đường tăng lên {{v:ch6.pc.sage.pre}}. Đây đúng là thiết kế "tách biểu diễn bản thân và láng giềng" mà Zhu và cộng sự chỉ ra là then chốt khi độ thuần nhất không đều [@zhu2020heterophily].

Bảng 6.7. F1 theo từng chủ đề trên tập test, cách chia ngẫu nhiên (trung bình 3 lần chạy).
{{t:ch6.perclass}}

Tóm lại, cạnh trích dẫn giúp khi (a) nút **có** cạnh, (b) lân cận **thuần nhất**, và (c) kiến trúc **không để láng giềng lấn át** thông tin riêng của nút; khi một điều kiện không thỏa, MLP trên văn bản là mốc rất khó vượt.

### 6.6.3. Đường học và biểu diễn học được

![Hình 6.6. Đường học (chia theo năm, lần chạy đầu): mất mát trên tập train và macro-F1 trên tập val (năm 2025).](../../../figures/tieuluan/ch6_gnn/ch6_learning.png){w=13}

Mất mát train của MLP, GCN, GraphSAGE giảm nhanh trong khoảng 30 vòng đầu rồi tiến gần 0, trong khi macro-F1 trên dữ liệu 2025 ổn định quanh 0,96–0,97 sau 20–30 vòng: có quá khớp nhẹ, được kiểm soát bằng dừng sớm. Mất mát của GAT dừng ở mức cao hơn vì dropout áp lên cả hệ số chú ý, nhưng chất lượng trên val không kém. Một lần huấn luyện GAT tốn khoảng {{v:ch6.gat_mlp_ratio}} lần thời gian của MLP do phải tính điểm chú ý trên từng cạnh, từng đầu.

![Hình 6.7. t-SNE của bài test (chia ngẫu nhiên) tô màu theo chủ đề: vector văn bản gốc (trái), lớp ẩn MLP (giữa), lớp ẩn GCN (phải).](../../../figures/tieuluan/ch6_gnn/ch6_tsne.png){w=15}

Hình 6.7 chiếu bài test xuống hai chiều bằng t-SNE [@vandermaaten2008tsne]. Ở vector văn bản gốc, chỉ thai kỳ tạo thành vùng riêng; típ 1 và típ 2 xen kẽ trong nhiều cụm nhỏ (cụm theo đề tài như biến chứng, công nghệ, dịch tễ hơn là theo típ bệnh), tiền tiểu đường nằm lẫn trong vùng típ 2. Sau huấn luyện, cả MLP và GCN đều sắp lại không gian thành bốn nhóm rõ ràng với hình ảnh tương tự nhau; ranh giới típ 2 – tiền tiểu đường vẫn là nơi lẫn nhiều nhất, khớp với F1 thấp nhất ở Bảng 6.7.

## 6.7. Giới hạn về độ sâu: hiện tượng làm trơn quá mức

Nếu một lớp gom thông tin 1 bước, sao không xếp 16 lớp? Li và cộng sự chỉ ra phép nhân Â là một dạng **làm trơn Laplace**: lặp nhiều lần, biểu diễn của mọi nút trong một thành phần liên thông hội tụ về cùng một vector, mô hình mất khả năng phân biệt nút [@li2018deeper]. Hiện tượng này gọi là **làm trơn quá mức (over-smoothing)** [@rusch2023oversmoothing]; về phổ, Â có trị riêng lớn nhất bằng 1, các trị riêng khác nhỏ hơn 1 về trị tuyệt đối, nên Â^K X tiến về phép chiếu lên vector riêng chính. Chương kiểm chứng trên cách chia theo năm bằng hai thí nghiệm: (a) theo SGC [@wu2019sgc], tính trước X_K = Â^K X (K = 0…64) rồi huấn luyện hồi quy logistic, đồng thời đo cosin trung bình giữa hai bài ngẫu nhiên trong nhóm có cạnh; (b) huấn luyện GCN 1, 2, 4, 8, 16 lớp.

Bảng 6.8. Lan truyền K bước (SGC) và GCN sâu dần, cách chia theo năm.
{{t:ch6.smoothing}}

![Hình 6.8. Làm trơn quá mức. (a) Lan truyền K bước rồi hồi quy logistic. (b) GCN sâu dần: accuracy của bài có cạnh và bài cô lập theo số lớp.](../../../figures/tieuluan/ch6_gnn/ch6_smoothing.png){w=14}

**(a)** Cosin trung bình tăng đều từ {{v:ch6.sgc.k0.cos}} (K = 0) lên {{v:ch6.sgc.k16.cos}} (K = 16) và {{v:ch6.sgc.k64.cos}} (K = 64): vector của các bài vốn khác nhau dần giống nhau, đây là làm trơn quá mức quan sát trực tiếp. Macro-F1 giảm đơn điệu từ {{v:ch6.sgc.k0.f1}} xuống {{v:ch6.sgc.k64.f1}}; ngay cả K = 1, 2 cũng không cải thiện ({{v:ch6.sgc.k1.f1}}, {{v:ch6.sgc.k2.f1}}) vì đặc trưng văn bản đã mạnh. Accuracy của **bài cô lập** cũng giảm ({{v:ch6.sgc.k0.iso}} → {{v:ch6.sgc.k64.iso}}) dù vector của chúng không đổi: bộ phân loại học trên vector đã làm trơn của đa số bài train có cạnh nên lệch phân phối với bài chưa làm trơn.

**(b)** Hai lớp tốt nhất ({{v:ch6.deep.l2.f1}}), bốn lớp gần như tương đương ({{v:ch6.deep.l4.f1}}), tám lớp giảm nhẹ ({{v:ch6.deep.l8.f1}}), 16 lớp sụp đổ ({{v:ch6.deep.l16.f1}}); một lớp ({{v:ch6.deep.l1.f1}}) là mô hình tuyến tính, thiếu khả năng biểu diễn. Tuy nhiên ở 16 lớp, bài cô lập ({{v:ch6.deep.l16.iso}}) sụp như bài có cạnh ({{v:ch6.deep.l16.conn}}), và cosin của biểu diễn ẩn không tăng theo độ sâu ({{v:ch6.deep.l2.cos}} ở 2 lớp, {{v:ch6.deep.l8.cos}} ở 8 lớp); vậy sự sụp đổ chủ yếu do **khó tối ưu** mạng sâu không có kết nối tắt và chuẩn hóa, còn trọng số học được phần nào chống lại làm trơn. GNN sâu còn gặp **nén quá mức (over-squashing)**: thông tin từ số nút tăng theo hàm mũ phải dồn vào một vector cố định chiều. Vì các lý do đó, GNN thực tế thường chỉ 2–3 lớp.

## 6.8. Dự đoán liên kết trích dẫn

Dự đoán liên kết hỏi cặp nút (u, v) chưa nối có nên có cạnh không; trong y sinh đó là dạng của câu hỏi "thuốc A có điều trị bệnh B không" (mục 6.10). Chương làm theo bộ tự mã hóa đồ thị [@kipf2016vgae]: giấu ngẫu nhiên 15% số cặp trích dẫn (5% val, 10% test) và chỉ dựng Â từ 85% còn lại; bộ mã hóa hai lớp (GCN hoặc MLP) biến mỗi bài thành vector z 64 chiều; điểm của cặp là z_uᵀ z_v; mất mát entropy chéo nhị phân với mẫu âm ngẫu nhiên bốc lại mỗi vòng; đo **AUC** và AP trên cạnh test, lặp 3 cách giấu cạnh. Mẫu âm ngẫu nhiên phần lớn là hai bài khác chủ đề nên rất dễ phân biệt, một nguồn đánh giá quá lạc quan phổ biến [@li2023linkpitfalls]; vì vậy chương chấm thêm với **mẫu âm cùng chủ đề**. Mốc không cần huấn luyện: cosin hai vector văn bản, số láng giềng chung và Adamic–Adar [@adamic2003; @libennowell2007].

Bảng 6.9. Dự đoán liên kết trích dẫn trên cạnh test (trung bình 3 lần chia; mỗi lần {{v:ch6.link.n_train}} cạnh train, {{v:ch6.link.n_test}} cạnh test).
{{t:ch6.link}}

![Hình 6.9. AUC dự đoán liên kết với mẫu âm ngẫu nhiên và mẫu âm cùng chủ đề.](../../../figures/tieuluan/ch6_gnn/ch6_link.png){w=13}

- **Cosin văn bản, không cần học, tốt nhất**: AUC {{v:ch6.link.cos.random}} (âm ngẫu nhiên) và {{v:ch6.link.cos.same_topic}} (âm cùng chủ đề). Hai bài trích dẫn nhau thường bàn cùng một vấn đề hẹp, điều vector MiniLM nắm bắt tốt.
- **Láng giềng chung và Adamic–Adar chỉ đạt {{v:ch6.link.cn.random}}**: đồ thị quá thưa, phần lớn cạnh test không có láng giềng chung nào trong đồ thị train nên điểm bằng 0 như gần hết mẫu âm.
- **MLP ({{v:ch6.link.mlp.random}}) và GCN ({{v:ch6.link.gcn.random}}) không vượt cosin văn bản**, và khoảng cách rộng ra với mẫu âm cùng chủ đề ({{v:ch6.link.mlp.same_topic}} và {{v:ch6.link.gcn.same_topic}}). Huấn luyện với mẫu âm dễ khiến mô hình chủ yếu học "cùng chủ đề thì có cạnh" và mất bớt thông tin chi tiết khi chiếu xuống 64 chiều; với GCN, phép trung bình làm mọi bài trong cùng lân cận giống nhau, có lợi để nhận ra cùng chủ đề nhưng không phân biệt được cặp nào thực sự trích dẫn nhau.

Kết quả minh họa đúng cảnh báo rằng mốc đơn giản thường rất mạnh và cách chọn mẫu âm quyết định kết luận [@li2023linkpitfalls]. Hướng cải thiện: huấn luyện với mẫu âm khó, bộ giải mã nhận cả z_u, z_v lẫn cosin văn bản, bổ sung trích dẫn ra ngoài tập để đồ thị bớt thưa.

## 6.9. GNN sáu lớp có kết nối tắt trên hai đồ thị

Mục 6.7 cho thấy xếp chồng nhiều lớp GCN làm kết quả giảm. Mục này thử mạng **sáu lớp có tham số** với **kết nối tắt** (ý tưởng của ResNet, mục 3.5) để thông tin gốc của nút luôn có đường đi thẳng lên lớp trên. Mạng là hợp của các hàm:

$$ f=D_6\circ G_5\circ G_4\circ G_3\circ G_2\circ R\circ D_1,\qquad G(H)=H+R(\hat{A}HW) $$

- **D₁, D₆**: H → HW + b, lớp tuyến tính áp cho từng nút, không nhìn láng giềng.
- **R**: ReLU, tạo phi tuyến.
- **G**: một vòng truyền thông điệp. Tính HW (biến đổi), nhân Â (trộn với láng giềng), qua ReLU, rồi **cộng lại H** (kết nối tắt). Khi đi ngược, số hạng H cho gradient một đường không bị nhân với Â, nên không tắt dần.

Bốn lớp G cho mỗi nút "nghe" được láng giềng cách bốn bước. Mã: `tieuluan/ch6_gnn/exp_deep.py`, lớp `ResGCN`.

Bảng 6.10. Phân loại chủ đề bài báo PubMed, chia ngẫu nhiên (trung bình ± độ lệch chuẩn, 3 lần chạy).
{{t:deep6.pubmed}}

Trên PubMed, macro-F1 của GCN sáu lớp là {{v:deep6.plain6.f1}} khi không có kết nối tắt và {{v:deep6.res6.f1}} khi có, so với {{v:deep6.gcn2.f1}} của GCN hai lớp và {{v:deep6.mlp.f1}} của MLP. Kết nối tắt giúp mạng sâu giữ được chất lượng, đúng với phân tích ở mục 6.7, nhưng mạng sâu vẫn không vượt MLP: vector văn bản đã chứa gần đủ thông tin về chủ đề.

Trên PrimeKG, bài toán là dự đoán cạnh bị giấu, dạng của câu hỏi "thuốc này có tác động lên gen kia không". Giấu 15% số cạnh (5% validation, 10% test, {{v:deep6.pk.test}} cạnh test). Mẫu âm thay một đầu bằng nút **cùng loại**, để mô hình không đoán được chỉ nhờ biết "thuốc thường nối với gen". Vì nút không có đặc trưng số, mỗi nút được gán một vector 64 chiều học được.

Bảng 6.11. Dự đoán cạnh bị giấu trên PrimeKG (trung bình ± độ lệch chuẩn, 3 cách giấu).
{{t:deep6.primekg}}

**Nhận xét.** Cấu trúc đồ thị chứa thông tin thật: Adamic–Adar đạt AUC {{v:deep6.pk.aa}}, hơn mức đoán bừa 0,5. Tuy vậy GCN sáu lớp ({{v:deep6.pk.gcn}}) **không** hơn cách chỉ học vector cho từng nút ({{v:deep6.pk.emb}}). Đồ thị nhỏ và đa số nút chỉ có một hai cạnh, nên truyền thông điệp qua bốn bước dễ kéo mọi nút về phía vài nút trung tâm như nút típ 2 và làm mờ khác biệt giữa chúng. Kết quả từ hai đồ thị thống nhất: GNN đáng dùng khi láng giềng mang thông tin mà nút chưa có, và mốc đơn giản luôn phải được báo cáo cạnh nó.

## 6.10. Ứng dụng y sinh

Kết quả của chương có thể phục vụ ngược lại KG: gợi ý **nhãn chủ đề** cho bài báo mới, gợi ý **tài liệu liên quan** cho agent "Thủ thư tri thức" của Project 01, và dùng độ thuần nhất để **kiểm tra chất lượng** quan hệ. Neo4j cũng có thư viện Graph Data Science làm sẵn một phần việc này [@neo4j2026gds]; chương tự cài bằng PyTorch để thấy rõ từng phép tính.

Trong y sinh, GNN dùng cùng nguyên lý trên dữ liệu phức tạp hơn nhiều. **Decagon** [@zitnik2018decagon] dựng đồ thị protein – thuốc, mỗi loại tác dụng phụ là một loại cạnh giữa hai thuốc, và dùng GCN nhiều quan hệ để dự đoán tác dụng phụ khi phối hợp thuốc, có ý nghĩa với bệnh nhân tiểu đường thường dùng nhiều thuốc cùng lúc. **TxGNN** [@huang2024txgnn] huấn luyện GNN trên **PrimeKG** [@chandak2023primekg], cùng nguồn đã cung cấp {{v:kg.Compound}} thuốc và các cạnh `TREATS`, `CONTRAINDICATED_FOR` cho KG của Chương 5, để dự đoán thuốc điều trị và chống chỉ định cho cả những bệnh **chưa có thuốc nào** (zero-shot, nhờ chuyển tri thức từ bệnh tương tự), kèm đường giải thích trên KG; trong KG của chương, "thuốc nào có thể điều trị tiểu đường thai kỳ?" là một bài dự đoán cạnh `Compound–TREATS–Disease` cùng dạng. Với phân tử, GNN dự đoán tính chất từ đồ thị nguyên tử – liên kết [@gilmer2017mpnn]. Dữ liệu y sinh vốn **là quan hệ**, nhưng đồ thị thiếu cạnh và thiên lệch về các bệnh được nghiên cứu nhiều, nên mọi dự đoán chỉ là **giả thuyết** cần kiểm chứng lâm sàng.

## 6.11. Giới hạn

- **Đặc trưng văn bản đã rất mạnh** (tóm tắt thường chứa tên bệnh), nên phần cải thiện mà cạnh mang lại bị giới hạn; trên đồ thị có đặc trưng yếu, vai trò của cấu trúc lớn hơn nhiều.
- **Đồ thị thưa**: tập bài chỉ gồm ba năm, bốn chủ đề nên đa số trích dẫn trỏ ra ngoài tập; {{v:ch6.isolated_pct}} số bài cô lập không được GNN giúp.
- **Thiên lệch chọn mẫu của típ 2** buộc cách chia theo năm bỏ típ 2; nhãn lấy từ truy vấn MeSH, không do chuyên gia gán.
- **Chưa dò siêu tham số rộng, chưa thử chế độ inductive** và dự đoán liên kết mới chia cạnh ngẫu nhiên. Đánh giá GNN nhạy với cách chia và siêu tham số [@shchur2018pitfalls], vì vậy chương báo cáo độ lệch chuẩn và hai cách chia.

## 6.12. Tiểu kết chương

Chương đã trình bày nền tảng học sâu trên đồ thị (ma trận kề, đẳng biến hoán vị, truyền thông điệp) và ba kiến trúc GCN, GraphSAGE, GAT, rồi thực nghiệm trên đồ thị trích dẫn {{v:ch6.nodes}} bài báo lấy từ KG Neo4j của Chương 5 bằng hai câu Cypher. Đồ thị có độ thuần nhất cao ({{v:ch6.h.random4}}) và cạnh mang thông tin thật: chỉ dùng cạnh, lan truyền nhãn đạt accuracy {{v:ch6.temporal3.lp.conn}} trên bài có cạnh; xáo trộn cạnh làm GCN tụt xuống macro-F1 {{v:ch6.random4.shuf.f1}}. Nhưng vì vector văn bản đã rất mạnh và {{v:ch6.isolated_pct}} số bài cô lập, chỉ GraphSAGE, kiến trúc tách thông tin của chính nút và của láng giềng, vượt MLP ({{v:ch6.random4.sage.f1}} so với {{v:ch6.random4.mlp.f1}}); GCN và GAT thua nhẹ do bị láng giềng khác chủ đề kéo lệch ở típ 2 và tiền tiểu đường. Lan truyền càng nhiều bước các bài càng giống nhau, 2 lớp là đủ; trong dự đoán liên kết, cosin văn bản (AUC {{v:ch6.link.cos.random}}) là mốc GCN chưa vượt được. Đóng góp chính của chương là chỉ ra **điều kiện** để GNN có ích (đồ thị thuần nhất, nút có đủ cạnh, đặc trưng riêng chưa đủ mạnh), áp dụng trực tiếp khi đưa GNN vào các bài toán y sinh có giá trị hơn trên cùng KG, như dự đoán thuốc – bệnh theo hướng TxGNN.
