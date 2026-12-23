# CHƯƠNG 7. AGENT THÔNG MINH VÀ HỆ ĐA AGENT

## 7.1. Mở đầu

Các chương trước xây dựng từng "năng lực" riêng lẻ: mô hình học máy dự đoán nguy cơ tiểu đường (Chương 2–4), Knowledge Graph và RAG để tra cứu có căn cứ (Chương 5). Một hệ thống thông minh hoàn chỉnh còn cần một thành phần biết **khi nào** dùng năng lực nào, **phối hợp** chúng ra sao và **tự điều chỉnh** theo kết quả. Thành phần đó là **agent thông minh** (intelligent agent, gọi tắt là agent); khi nhiều agent cùng làm việc, ta có **hệ đa agent** (Multi-Agent System, MAS).

Chương này trình bày lý thuyết agent và MAS từ định nghĩa cơ bản tới các giao thức mới nhất (MCP, A2A năm 2024–2025), học tăng cường và quá trình quyết định Markov, mô hình tin cậy trong MAS của Nguyễn Mạnh Hùng và Trần Đình Quế, rồi kiểm chứng bằng bốn thực nghiệm nhỏ, tái lập được, cùng xoay quanh bài toán tiểu đường:

1. một **MDP** cho agent tư vấn lối sống người tiền tiểu đường, giải bằng value iteration và học bằng Q-learning (mục 7.8–7.9);
2. **ba kiến trúc MAS** (tập trung, phi tập trung theo Contract Net, phân cấp) mô phỏng trên cùng bài toán sàng lọc có agent hỏng (mục 7.6);
3. **vết hội thoại FIPA-ACL** của giao thức Contract Net in ra từ mô phỏng (mục 7.7);
4. **mô hình tin cậy** kết hợp kinh nghiệm và uy tín khi có agent nói dối (mục 7.10).

Xuyên suốt chương, các khái niệm được đối chiếu với hệ đa agent đã cài đặt của Project 01 (phòng khám AI bảy agent trong `project01/mas/`), nhưng chi tiết cài đặt của Project được trình bày ở báo cáo riêng. Mã nguồn thực nghiệm của chương nằm trong gói `tieuluan/ch7_agents/`, chỉ dùng Python và NumPy, chạy hết trong vài phút trên CPU.

### 7.1.1. Dữ liệu của chương

Hệ đa agent ít có bộ dữ liệu công khai phù hợp, nên chương dùng một bộ dữ liệu thật và hai bộ mô phỏng có thể sinh lại.

Bảng 7.1. Ba nguồn dữ liệu của Chương 7.
| Dữ liệu | Nguồn | Kích cỡ | Đầu ra | Dùng ở |
|---|---|---|---|---|
| Hồ sơ NHANES 08/2021–08/2023 | [cdc.gov/nchs/nhanes](https://www.cdc.gov/nchs/nhanes/) | {{v:d7.n}} người từ 20 tuổi chưa mắc tiểu đường | trạng thái s của MDP | mục 7.8 |
| Vết thông điệp giữa các agent | mô phỏng, `mas_sim.py` | ba kiến trúc, bốn mức quy mô | thời gian, số thông điệp, tỉ lệ hoàn thành | mục 7.6, 7.7 |
| Giao dịch giữa agent điều phối và agent tư vấn | mô phỏng, `trust.py` | 300 ca × 8 agent tư vấn mỗi lần chạy | lời khuyên đúng hay sai | mục 7.10 |

Bảng 7.2. Bốn người trong NHANES được đổi thành trạng thái của MDP.
{{t:d7.sample}}

![Hình 7.1. Phân bố của người trong NHANES theo sáu trạng thái và can thiệp mà chính sách tối ưu (mục 7.8) chọn cho từng trạng thái.](../../../figures/tieuluan/ch7_agents/ch7_nhanes_states.png){w=15}

**Nhận xét.** Trạng thái đông nhất là "{{v:d7.top_state}}" ({{v:d7.top_n}} người), nhưng có {{v:d7.pre}} người ({{v:d7.pre_pct}}) ở mức tiền tiểu đường, chính là nhóm mà agent tư vấn lối sống nhắm tới. Chính sách tối ưu đề nghị chương trình lối sống tích cực cho toàn bộ nhóm này. Đây là minh họa cách agent dùng chính sách trên hồ sơ thật; các tham số của MDP có phần giả định, nên kết quả không phải khuyến nghị y khoa.

## 7.2. Agent thông minh và môi trường

### 7.2.1. Định nghĩa

Theo Russell và Norvig, **agent** là bất cứ thứ gì *cảm nhận* (perceive) môi trường qua cảm biến (sensor) và *tác động* (act) lên môi trường qua bộ tác động (actuator) [@russell2021]. Định nghĩa này rộng: một bộ điều nhiệt cũng là agent. Điều làm agent trở nên **thông minh** là cách nó chọn hành động. Russell và Norvig gọi một agent là **hợp lý** (rational) nếu với mỗi chuỗi cảm nhận có thể có, nó chọn hành động được kỳ vọng làm tối đa thước đo hiệu năng, dựa trên chuỗi cảm nhận đó và tri thức sẵn có. Về hình thức, hành vi của agent là một **hàm agent** ánh xạ lịch sử cảm nhận thành hành động:

$$ f:\mathcal{P}^{*}\rightarrow\mathcal{A} $$ (7.1)

trong đó 𝒫∗ là tập mọi chuỗi cảm nhận và 𝒜 là tập hành động. **Chương trình agent** là phần mềm cài đặt hàm này trên một nền tính toán cụ thể (gọi là kiến trúc).

Wooldridge và Jennings bổ sung bốn tính chất phân biệt agent với chương trình thông thường [@wooldridge1995agents; @wooldridge2009mas]:

- **Tự chủ (autonomy)**: hoạt động mà không cần con người hay hệ khác can thiệp trực tiếp, tự kiểm soát hành động và trạng thái nội bộ;
- **Phản ứng (reactivity)**: nhận biết môi trường và phản hồi kịp thời khi môi trường thay đổi;
- **Chủ động (pro-activeness)**: không chỉ phản ứng mà còn chủ động hành động để đạt mục tiêu;
- **Năng lực xã hội (social ability)**: tương tác với agent khác (và con người) qua một ngôn ngữ giao tiếp.

### 7.2.2. Môi trường và mô tả PEAS

Thiết kế một agent bắt đầu từ việc mô tả **bài toán** của nó bằng bốn thành phần PEAS: thước đo hiệu năng (Performance), môi trường (Environment), bộ tác động (Actuators) và cảm biến (Sensors) [@russell2021]. Bảng 7.3 mô tả PEAS cho agent tư vấn tiểu đường, cũng là bài toán của Project 01.

Bảng 7.3. Mô tả PEAS của agent tư vấn nguy cơ tiểu đường.
| Thành phần | Nội dung |
|---|---|
| Performance (thước đo hiệu năng) | phát hiện đúng người nguy cơ cao (độ nhạy), ít báo động giả, lời khuyên có căn cứ và trích dẫn, không bỏ sót dấu hiệu nguy hiểm, thời gian phản hồi |
| Environment (môi trường) | người dùng/bệnh nhân, hồ sơ sức khỏe, cơ sở tri thức (Knowledge Graph, tài liệu NIDDK/ADA), các agent khác trong hệ |
| Actuators (bộ tác động) | câu trả lời, mức nguy cơ, cảnh báo, kế hoạch lối sống, thông điệp gửi agent khác, báo cáo PDF |
| Sensors (cảm biến) | biểu mẫu hồ sơ (tuổi, BMI, huyết áp, đường huyết...), câu hỏi văn bản hoặc giọng nói, kết quả truy vấn KG, thông điệp từ agent khác |

Môi trường được phân loại theo bảy chiều; mỗi chiều quyết định loại kiến trúc phù hợp (Bảng 7.4).

Bảng 7.4. Các chiều phân loại môi trường và vị trí của bài toán tư vấn tiểu đường.
| Chiều | Hai cực | Bài toán tư vấn tiểu đường |
|---|---|---|
| Quan sát được | đầy đủ / một phần | **một phần**: không đo được trực tiếp tình trạng chuyển hóa, chỉ có hồ sơ khai báo và vài xét nghiệm |
| Tác động | tất định / ngẫu nhiên | **ngẫu nhiên**: cùng một lời khuyên, kết quả mỗi người khác nhau |
| Liên tiếp | từng đợt (episodic) / tuần tự (sequential) | một lần khám là từng đợt; quản lý lối sống nhiều năm là **tuần tự** |
| Thay đổi theo thời gian | tĩnh / động | **động**: chỉ số thay đổi trong khi agent đang cân nhắc |
| Không gian | rời rạc / liên tục | chỉ số đo là **liên tục**; mức nguy cơ, hành động là rời rạc |
| Số agent | một / nhiều | **nhiều**: bảy agent của Project 01 cùng người dùng |
| Hiểu biết về luật | đã biết / chưa biết | **chưa biết đầy đủ**: xác suất tiến triển bệnh chỉ ước lượng từ nghiên cứu |

### 7.2.3. Cảm nhận, trạng thái, hành động, mục tiêu và ra quyết định

- **Cảm nhận (perception)** là dữ liệu agent nhận được tại một thời điểm, ví dụ hồ sơ "52 tuổi, BMI 31, huyết áp cao".
- **Trạng thái (state)** là biểu diễn nội bộ của agent về thế giới, tổng hợp từ lịch sử cảm nhận và tri thức. Vì môi trường chỉ quan sát được một phần, trạng thái là **niềm tin** (belief) chứ không phải sự thật: agent "tin" người này có nguy cơ 31% dựa trên mô hình.
- **Hành động (action)** là thứ agent làm để thay đổi môi trường hoặc chính nó: trả lời, cảnh báo, gọi công cụ, gửi thông điệp.
- **Mục tiêu (goal)** là tập trạng thái mong muốn ("người dùng được tầm soát nếu nguy cơ cao"); khi mức độ mong muốn có nhiều cấp, mục tiêu được lượng hóa bằng **hàm tiện ích** (utility) hoặc **phần thưởng** (reward).
- **Ra quyết định (decision-making)** là cơ chế chọn hành động từ trạng thái và mục tiêu: tra luật, tìm kế hoạch, hoặc chọn hành động có tiện ích kỳ vọng lớn nhất:

$$ a^{*}=\mathrm{arg\,max}_{a\in\mathcal{A}}\ \sum_{s^{\prime}}P(s^{\prime}\mid s,a)\,U(s^{\prime}) $$ (7.2)

với P(s′ | s, a) là xác suất trạng thái kế tiếp và U là tiện ích. Mục 7.8 mở rộng công thức này cho chuỗi quyết định nhiều bước (MDP).

:::question 29
What is an Intelligent Agent? Explain the concepts of environment, perception, state, action, goal, and decision-making. (Agent thông minh là gì? Giải thích môi trường, cảm nhận, trạng thái, hành động, mục tiêu và ra quyết định.)
:::

:::answer
**Định nghĩa.** Agent là hệ thống *cảm nhận* môi trường qua cảm biến và *tác động* lên môi trường qua bộ tác động; agent **thông minh (hợp lý)** chọn hành động được kỳ vọng tối đa hóa thước đo hiệu năng dựa trên những gì nó cảm nhận và biết (Russell–Norvig), mô tả bằng hàm agent f: 𝒫∗ → 𝒜 (7.1). Bốn tính chất: tự chủ, phản ứng, chủ động hướng mục tiêu, năng lực xã hội (Wooldridge–Jennings).

**Các khái niệm (agent tư vấn tiểu đường, Bảng 7.3–7.4):**
- **Môi trường**: mọi thứ agent tương tác (bệnh nhân, hồ sơ, cơ sở tri thức, agent khác); ở đây quan sát được một phần, ngẫu nhiên, tuần tự, động, đa agent.
- **Cảm nhận**: dữ liệu nhận tại một thời điểm (biểu mẫu hồ sơ, câu hỏi, kết quả truy vấn).
- **Trạng thái**: biểu diễn nội bộ tổng hợp từ lịch sử cảm nhận; là niềm tin, ví dụ "nguy cơ ước lượng 31%".
- **Hành động**: trả lời, cảnh báo, gọi công cụ, gửi thông điệp.
- **Mục tiêu**: trạng thái mong muốn, lượng hóa bằng tiện ích hoặc phần thưởng.
- **Ra quyết định**: chọn hành động từ trạng thái và mục tiêu, ví dụ a∗ = arg max Σ P(s′|s,a)·U(s′) (7.2).

**Ví dụ định lượng.** Trong MDP của mục 7.8 (trạng thái = mức HbA1c × nhóm BMI, hành động = bốn loại can thiệp), value iteration cho thấy {{v:ch7.mdp.policy_text}} (Bảng 7.16).
:::

## 7.3. Kiến trúc agent

### 7.3.1. Kiến trúc tổng quát

Mọi agent, dù là bộ điều nhiệt hay trợ lý dùng mô hình ngôn ngữ lớn, đều có thể mô tả bằng năm khối trên Hình 7.2:

![Hình 7.2. Kiến trúc tổng quát của một agent: đầu vào (cảm biến) cập nhật trạng thái nội bộ; cơ chế quyết định dùng trạng thái, tri thức và mục tiêu để chọn hành động; đầu ra tác động trở lại môi trường. Khung bên phải là cách Project 01 hiện thực vòng lặp này.](../../../figures/tieuluan/ch7_agents/ch7_agent_loop.png){w=16}

1. **Đầu vào (input / perception)**: thu dữ liệu từ môi trường và chuẩn hóa (ví dụ hàm `normalize` chuẩn hóa hồ sơ trong Project 01, nhận dạng giọng nói).
2. **Xử lý nội bộ (internal processing)**: cập nhật trạng thái/niềm tin từ cảm nhận mới; với môi trường quan sát một phần, bước này cần một **mô hình** về cách thế giới thay đổi.
3. **Tri thức (knowledge)**: những gì agent biết sẵn hoặc học được: luật chuyên gia, Knowledge Graph, mô hình học máy đã huấn luyện, bảng Q.
4. **Cơ chế quyết định (decision mechanism)**: chọn hành động theo luật, theo kế hoạch đạt mục tiêu, theo tiện ích kỳ vọng hoặc theo chính sách đã học.
5. **Đầu ra (output / actuation)**: thực thi hành động: trả lời, gọi công cụ, gửi thông điệp; kết quả lại trở thành cảm nhận ở vòng sau.

### 7.3.2. Năm kiểu agent theo mức độ "suy nghĩ"

Russell và Norvig phân loại chương trình agent theo cách cơ chế quyết định dùng thông tin [@russell2021]. Bảng 7.5 tóm tắt và chỉ ra agent tương ứng trong Project 01.

Bảng 7.5. Các kiểu kiến trúc agent và ví dụ trong Project 01.
| Kiểu agent | Cách quyết định | Ưu / nhược | Ví dụ trong Project 01 |
|---|---|---|---|
| Phản xạ đơn giản (simple reflex) | luật điều kiện → hành động trên cảm nhận hiện tại | nhanh, dễ kiểm chứng / không nhớ, không lường trước | Hộ lý an toàn (`rules.py`): "đường huyết đói ≥ 126 mg/dL → cảnh báo đỏ" |
| Phản xạ dựa mô hình (model-based) | giữ trạng thái nội bộ cập nhật bằng mô hình thế giới | xử lý được môi trường quan sát một phần | Bác sĩ dữ liệu: mô hình MLP suy ra nguy cơ (trạng thái ẩn) từ hồ sơ |
| Dựa mục tiêu (goal-based) | tìm chuỗi hành động đưa tới trạng thái mục tiêu | linh hoạt khi mục tiêu đổi / tốn tìm kiếm | Bác sĩ trưởng: mục tiêu "kết luận có căn cứ", lần lượt mời các agent cần thiết |
| Dựa tiện ích (utility-based) | chọn hành động có tiện ích kỳ vọng lớn nhất (7.2) | cân bằng được nhiều mục tiêu xung đột | Bác sĩ phản biện: nâng mức nguy cơ khi bỏ sót tốn kém hơn báo động giả |
| Agent học (learning) | bộ phận học cải thiện bộ phận quyết định từ phản hồi | thích nghi / cần dữ liệu, khó bảo đảm an toàn | Huấn luyện viên (`rl.py`): Q-learning học lịch ăn uống, vận động |

### 7.3.3. Kiến trúc BDI

Kiến trúc **BDI (Belief–Desire–Intention)** của Rao và Georgeff mô hình hóa agent theo lý thuyết hành động có chủ đích của con người [@rao1995bdi]. **Niềm tin** (belief) là những gì agent cho là đúng về thế giới; **mong muốn** (desire) là các trạng thái nó muốn đạt; **ý định** (intention) là những mong muốn mà agent đã cam kết theo đuổi bằng một kế hoạch cụ thể. Vòng lặp BDI gồm: cập nhật niềm tin từ cảm nhận → sinh các lựa chọn → lọc thành ý định → thực thi bước tiếp theo của kế hoạch → xem xét lại ý định khi niềm tin thay đổi. Điểm mạnh của BDI là **cam kết có kiểm soát**: agent không bỏ kế hoạch vì một thay đổi nhỏ nhưng biết từ bỏ khi kế hoạch không còn khả thi. Ví dụ: Bác sĩ trưởng của Project 01 tin "nguy cơ trung bình", mong muốn "kết luận an toàn", và theo đuổi ý định "mời Bác sĩ phản biện kiểm tra chéo"; khi phản biện phát hiện đường huyết đo trực tiếp mâu thuẫn, niềm tin được cập nhật và kết luận được nâng mức.

### 7.3.4. Agent dùng mô hình ngôn ngữ lớn

Từ 2023, kiến trúc agent phổ biến nhất trong công nghiệp dùng **LLM làm cơ chế quyết định** [@wang2024llmagents]. Bốn thành phần thường gặp: (1) **hồ sơ/vai trò** (prompt hệ thống định nghĩa agent là ai); (2) **bộ nhớ** ngắn hạn (ngữ cảnh hội thoại) và dài hạn (cơ sở dữ liệu vector, KG như Chương 5); (3) **lập kế hoạch**; (4) **hành động qua công cụ** (tool use). Mẫu **ReAct** xen kẽ *suy luận* (Thought) và *hành động* (Action) rồi đọc *quan sát* (Observation) từ công cụ, lặp đến khi đủ thông tin để trả lời; trên các bài hỏi đáp đa bước, ReAct giảm ảo giác so với chỉ suy luận vì mỗi bước được neo vào kết quả tra cứu [@yao2023react]. **Toolformer** cho thấy mô hình ngôn ngữ có thể tự học khi nào gọi API (máy tính, tìm kiếm) [@schick2023toolformer]. Khung **AutoGen** tổ chức nhiều agent LLM hội thoại với nhau và với công cụ [@wu2024autogen].

Ví dụ với câu hỏi "A1C 6,1% có phải tiểu đường không?": Thought: cần ngưỡng chẩn đoán → Action: truy vấn KG `DIAGNOSED_BY` → Observation: "5,7–6,4% là tiền tiểu đường" → trả lời kèm trích dẫn ADA. Agent LLM vẫn là năm khối của Hình 7.2 (LLM là cơ chế quyết định, ngữ cảnh là trạng thái, công cụ là bộ tác động), nhưng quyết định sinh bằng ngôn ngữ tự nhiên nên linh hoạt mà khó kiểm chứng; vì vậy Project 01 giữ các quyết định an toàn ở dạng luật xác định.

:::question 30
Describe the general architecture of an Intelligent Agent. What are the roles of the agent's input, internal processing, knowledge, decision mechanism, and output? (Kiến trúc tổng quát của agent; vai trò của đầu vào, xử lý nội bộ, tri thức, cơ chế quyết định và đầu ra.)
:::

:::answer
**Kiến trúc tổng quát (Hình 7.2)** là vòng lặp cảm nhận – suy nghĩ – hành động gồm năm khối:

1. **Đầu vào (cảm biến)**: thu và chuẩn hóa dữ liệu (biểu mẫu hồ sơ, câu hỏi, thông điệp từ agent khác).
2. **Xử lý nội bộ**: cập nhật trạng thái/niềm tin từ cảm nhận mới, dùng mô hình thế giới khi môi trường quan sát một phần (MLP biến hồ sơ thành xác suất tiểu đường).
3. **Tri thức**: luật chuyên gia, KG (ngưỡng ADA trên cạnh `DIAGNOSED_BY`), mô hình đã huấn luyện, bảng Q.
4. **Cơ chế quyết định**: chọn hành động theo luật, theo mục tiêu, theo tiện ích kỳ vọng, hoặc theo chính sách học được π(s); với agent LLM là vòng ReAct suy luận – gọi công cụ – quan sát.
5. **Đầu ra (bộ tác động)**: trả lời, cảnh báo, gọi công cụ, gửi thông điệp; kết quả quay lại thành cảm nhận.

**Biến thể (Bảng 7.5):** phản xạ đơn giản (Hộ lý an toàn), dựa mô hình (Bác sĩ dữ liệu), dựa mục tiêu (Bác sĩ trưởng), dựa tiện ích (Bác sĩ phản biện), agent học (Huấn luyện viên Q-learning); BDI tách niềm tin – mong muốn – ý định.

**Minh chứng.** Trong MDP của mục 7.8, tri thức là P và R, cơ chế quyết định là π∗ tìm bằng value iteration sau {{v:ch7.mdp.vi_iter}} vòng; khi không biết P, R, bộ phận học (Q-learning) ước lượng lại π∗ từ tương tác.
:::

## 7.4. Agent khác thành phần phần mềm truyền thống ở đâu

Một hàm, một lớp đối tượng hay một dịch vụ web cũng nhận đầu vào và trả đầu ra, vậy điều gì làm một thành phần trở thành agent? Franklin và Graesser định nghĩa agent tự trị là hệ thống nằm trong một môi trường, cảm nhận và tác động lên môi trường **theo thời gian**, **theo đuổi chương trình nghị sự riêng** để ảnh hưởng tới những gì nó sẽ cảm nhận về sau [@franklin1997agent]. Wooldridge tóm lại bằng một câu: đối tượng *làm* điều được gọi, agent *quyết định* có làm hay không và làm thế nào [@wooldridge2009mas]. Bảng 7.6 so sánh theo năm tiêu chí.

Bảng 7.6. So sánh agent AI với thành phần phần mềm truyền thống.
| Tiêu chí | Thành phần phần mềm truyền thống | Agent AI | Ví dụ trong Project 01 |
|---|---|---|---|
| Tự chủ | thực thi khi được gọi, luồng điều khiển do bên gọi quyết định | tự quyết định hành động nào, khi nào, có thể từ chối hoặc hỏi lại | Bác sĩ phản biện tự quyết định có mở vòng tranh luận thứ hai hay không |
| Hướng mục tiêu | thực hiện đặc tả chức năng cố định | theo đuổi mục tiêu, tự chọn cách đạt; có thể đổi kế hoạch | Huấn luyện viên RL chọn chuỗi hành động để tối đa thời gian đường huyết trong ngưỡng |
| Suy luận | thuật toán xác định, viết sẵn từng nhánh | suy luận trên tri thức và trạng thái (luật, xác suất, LLM) để xử lý tình huống chưa viết sẵn | suy luận nhiều bước trên KG: yếu tố nguy cơ → bệnh → lời khuyên |
| Dùng công cụ | gọi thư viện/API theo mã viết cứng | chọn công cụ phù hợp lúc chạy (ReAct, MCP) | Thủ thư tri thức chọn truy vấn đồ thị hoặc tìm văn bản tùy câu hỏi |
| Tương tác với agent khác | giao diện lập trình cố định (gọi hàm, REST) | giao tiếp bằng thông điệp có ngữ nghĩa (performative), thương lượng, ủy thác, tranh luận | Bác sĩ trưởng ủy thác; Bác sĩ phản biện tranh luận với Bác sĩ dữ liệu |

Ranh giới này là **mức độ**: bọc một lời gọi LLM vào một lớp không làm nó tự chủ nếu luồng điều khiển vẫn cố định; ngược lại Hộ lý an toàn chỉ dùng luật nhưng vẫn là agent vì nó liên tục giám sát và tự phát cảnh báo. Trong y tế, tự chủ càng cao thì càng cần cơ chế kiểm soát (luật ưu tiên, phản biện, con người phê duyệt).

:::question 37
What are the differences between an AI agent and a traditional software component? Discuss autonomy, goal-directed behavior, reasoning, tool usage, and interaction with other agents. (Khác biệt giữa agent AI và thành phần phần mềm truyền thống về tự chủ, hướng mục tiêu, suy luận, dùng công cụ, tương tác.)
:::

:::answer
**Ý chính.** Thành phần truyền thống *làm điều được gọi* theo đặc tả cố định; agent *quyết định có làm, làm gì và làm thế nào* để đạt mục tiêu, trong vòng lặp cảm nhận – hành động kéo dài theo thời gian (Franklin–Graesser; Wooldridge). So sánh theo năm tiêu chí (Bảng 7.6):

- **Tự chủ**: hàm chỉ chạy khi được gọi; agent tự kiểm soát hành động, có thể từ chối, hỏi lại, tự khởi xướng (Hộ lý an toàn tự phát cảnh báo).
- **Hướng mục tiêu**: agent tự chọn chuỗi hành động; agent MDP của chương không được viết sẵn "tiền tiểu đường thì khuyên lối sống tích cực" mà tự suy ra từ tiện ích kỳ vọng, và đổi lựa chọn khi chi phí đổi (Bảng 7.17).
- **Suy luận**: mã truyền thống có sẵn từng nhánh; agent suy luận trên luật, KG, xác suất, LLM để xử lý tình huống chưa lường trước.
- **Dùng công cụ**: agent chọn công cụ lúc chạy (ReAct, MCP), ví dụ chọn truy vấn đồ thị hay tìm văn bản tùy câu hỏi.
- **Tương tác**: agent trao đổi thông điệp có ngữ nghĩa (`cfp`, `propose`, `inform`...), thương lượng, ủy thác, tranh luận (vết Contract Net, Bảng 7.13).

Ranh giới là mức độ: bọc LLM vào một lớp không tự làm nó thành agent; trong y tế, tự chủ cao phải đi kèm kiểm soát (luật ưu tiên, phản biện, người phê duyệt).
:::

## 7.5. Từ một agent đến hệ đa agent

### 7.5.1. Hệ một agent và hệ đa agent

**Hệ một agent** (single-agent) có một chủ thể ra quyết định duy nhất; mọi thứ khác (kể cả công cụ) là môi trường. **Hệ đa agent** là hệ gồm nhiều agent tương tác, mỗi agent có thông tin hoặc năng lực chưa đầy đủ để tự giải toàn bộ bài toán, không có điều khiển toàn cục bắt buộc, dữ liệu phân tán và tính toán bất đồng bộ [@wooldridge2009mas]. Bảng 7.7 so sánh hai cách tổ chức.

Bảng 7.7. Hệ một agent và hệ đa agent.
| Tiêu chí | Hệ một agent | Hệ đa agent |
|---|---|---|
| Ra quyết định | một chủ thể, nhìn toàn cục | nhiều chủ thể, mỗi agent nhìn cục bộ |
| Tri thức, năng lực | tập trung trong một agent | phân tán, chuyên môn hóa theo vai trò |
| Độ phức tạp thiết kế | thấp, dễ gỡ lỗi | cao: cần giao thức giao tiếp, phối hợp, giải quyết xung đột |
| Khả năng mở rộng | giới hạn bởi một agent | thêm agent để thêm năng lực hoặc thông lượng |
| Chịu lỗi | một điểm hỏng | có thể dự phòng, thay thế agent hỏng (tùy kiến trúc, mục 7.6) |
| Chi phí | ít thông điệp | tốn thông điệp, độ trễ phối hợp |

Nhiều agent hợp tác giải hiệu quả hơn các bài toán **phân tán tự nhiên** (mỗi bệnh viện giữ hồ sơ riêng), **cần nhiều chuyên môn khác loại** (học sâu, tra cứu tri thức, luật an toàn, lập kế hoạch), **song song hóa được** (sàng lọc hàng nghìn hồ sơ), **cần kiểm tra chéo** (agent phản biện) hoặc **cần chịu lỗi và mở rộng**. Khi bài toán nhỏ và tuần tự, chia nhiều agent chỉ thêm chi phí giao tiếp và điểm lỗi; nghiên cứu MAST 2025 cho thấy nhiều hệ đa agent dùng LLM thất bại chính vì lỗi đặc tả vai trò và lệch pha giữa các agent [@cemri2025mast].

:::question 31
Distinguish a single-agent system from a Multi-Agent System (MAS). What problems can be solved more effectively through multiple cooperating agents? (Phân biệt hệ một agent và hệ đa agent; bài toán nào giải tốt hơn bằng nhiều agent hợp tác?)
:::

:::answer
**Phân biệt (Bảng 7.7).** Hệ một agent có một chủ thể ra quyết định với tri thức tập trung: dễ thiết kế, ít thông điệp nhưng là một điểm hỏng và khó mở rộng. Hệ đa agent gồm nhiều agent tự chủ với thông tin cục bộ, không có điều khiển toàn cục bắt buộc, phải giao tiếp, phối hợp, giải quyết xung đột; đổi lại có chuyên môn hóa, song song, dự phòng.

**Bài toán hợp với MAS:** (1) *phân tán tự nhiên* (nhiều phòng khám chia sẻ đánh giá, mục 7.10); (2) *cần nhiều chuyên môn khác loại* (Project 01 tách bảy agent: dự đoán, tri thức, luật an toàn, phản biện, RL, báo cáo, điều phối); (3) *song song hóa được*: khi tăng từ {{v:ch7.mas.small_agents}} lên {{v:ch7.mas.big_agents}} agent (bệnh nhân tăng theo), kiến trúc phi tập trung giữ thời gian hoàn thành gần như không đổi ({{v:ch7.mas.dec.ms_small}} → {{v:ch7.mas.dec.ms_big}}); (4) *cần kiểm tra chéo* (agent phản biện); (5) *cần chịu lỗi*: khi 25% agent thực thi hỏng, kiến trúc tập trung và phi tập trung vẫn xử lý xong {{v:ch7.mas.cen.done25}} và {{v:ch7.mas.dec.done25}} hồ sơ (Bảng 7.10).

**Không nên dùng MAS** khi bài toán nhỏ, tuần tự: chi phí phối hợp và lỗi giao tiếp (MAST 2025) lớn hơn lợi ích.
:::

### 7.5.2. Kiến trúc của hệ đa agent

Một MAS được mô tả bằng năm khía cạnh:

- **Vai trò (role)**: tập trách nhiệm, quyền và giao thức mà một agent đảm nhận trong tổ chức; cùng một agent có thể đóng nhiều vai, một vai có thể do nhiều agent đảm nhận. Trần Đình Quế và Nguyễn Mạnh Sơn đề xuất mô hình hóa vai trò để tổ chức các MAS mở, phân tán: vai trò được đặc tả độc lập với agent cụ thể, nhờ đó agent có thể gia nhập, rời đi hoặc đổi vai mà cấu trúc tổ chức vẫn giữ nguyên [@tran2010roles].
- **Giao tiếp (communication)**: cách agent trao đổi thông tin: thông điệp, tri thức dùng chung, ủy thác (mục 7.7).
- **Phối hợp (coordination)**: quản lý sự phụ thuộc giữa các hoạt động của nhiều agent (thứ tự, tài nguyên dùng chung, tránh trùng việc).
- **Hợp tác (cooperation)**: các agent cùng hướng tới mục tiêu chung, chấp nhận chia sẻ thông tin và công việc; ngược lại là **cạnh tranh** (đấu giá, thương lượng giữa các bên lợi ích riêng).
- **Phân công nhiệm vụ (task allocation)**: phân rã bài toán thành nhiệm vụ con và gán cho agent phù hợp, tĩnh (thiết kế sẵn) hoặc động (đấu thầu Contract Net, mục 7.7.3).

Trong Project 01, bảy vai trò (điều phối, dự đoán, tri thức, an toàn, phản biện, huấn luyện viên RL, báo cáo) giao tiếp bằng các sự kiện có kiểu (`handoff`, `cite`, `alert`, `debate`...) qua một trạng thái hội chẩn dùng chung; phối hợp tập trung do Bác sĩ trưởng quyết định thứ tự; các agent hợp tác vì cùng mục tiêu tư vấn an toàn, trong đó phản biện được quyền bác bỏ kết luận của mô hình; phân công tĩnh theo chuyên môn.

:::question 32
Explain the architecture of a Multi-Agent System. Describe agent roles, communication, coordination, cooperation, and task allocation. (Kiến trúc MAS: vai trò, giao tiếp, phối hợp, hợp tác, phân công nhiệm vụ.)
:::

:::answer
**Kiến trúc MAS** gồm các agent tự chủ trong một tổ chức, mô tả bằng năm khía cạnh:

- **Vai trò**: tập trách nhiệm, quyền, giao thức gắn với một vị trí, tách khỏi agent cụ thể để agent gia nhập, rời đi, đổi vai được (mô hình vai trò của Trần Đình Quế – Nguyễn Mạnh Sơn cho MAS mở). Project 01 có 7 vai trò, từ điều phối tới phản biện và báo cáo.
- **Giao tiếp**: thông điệp có ngữ nghĩa (FIPA-ACL), tri thức dùng chung (blackboard, Knowledge Graph), ủy thác; giao thức mới MCP và A2A.
- **Phối hợp**: quản lý phụ thuộc giữa hoạt động (thứ tự, tài nguyên, tránh trùng), theo kiểu tập trung, phi tập trung hoặc phân cấp (mục 7.6).
- **Hợp tác**: cùng mục tiêu chung, chia sẻ thông tin và công việc; khi agent có thể cung cấp thông tin sai, hợp tác cần mô hình tin cậy (mục 7.10).
- **Phân công nhiệm vụ**: phân rã và gán việc, tĩnh theo thiết kế hoặc động bằng đấu thầu Contract Net.

**Ví dụ.** Project 01 phối hợp tập trung, phân công tĩnh theo chuyên môn, có phản biện. Mô phỏng của chương phân công động {{v:ch7.mas.small_patients}} hồ sơ × 3 bước cho {{v:ch7.mas.small_agents}} agent; trong vết Contract Net (Bảng 7.13), agent quản lý phát `cfp`, nhận `propose`, chọn agent xong sớm nhất và đấu thầu lại khi agent thắng thầu hỏng.
:::

## 7.6. Ba kiến trúc tổ chức: tập trung, phi tập trung, phân cấp

### 7.6.1. Mô tả

Horling và Lesser khảo sát các mô hình tổ chức MAS và chỉ ra rằng không có cấu trúc nào tốt nhất cho mọi bài toán; mỗi cấu trúc đổi một số tính chất lấy tính chất khác [@horling2004org]. Ba cấu trúc cơ bản (Hình 7.3):

![Hình 7.3. Ba kiến trúc tổ chức trên cùng bài toán sàng lọc. (a) Tập trung: một coordinator giao mọi việc. (b) Phi tập trung: không có nút điều phối chung, mỗi hồ sơ tự tổ chức đấu thầu. (c) Phân cấp: cấp trên chia việc cho trưởng nhóm, mỗi trưởng nhóm điều phối nhóm nhỏ.](../../../figures/tieuluan/ch7_agents/ch7_architectures.png){w=16}

- **Tập trung (centralized)**: một coordinator nắm trạng thái toàn cục và giao việc cho mọi agent; Project 01 thuộc loại này.
- **Phi tập trung (decentralized)**: các agent ngang hàng, tự thương lượng; mỗi agent chỉ biết thông tin cục bộ. Cơ chế điển hình là Contract Net hoặc đấu giá.
- **Phân cấp (hierarchical)**: cây quản lý nhiều tầng; mỗi nút quản lý một nhóm con, lỗi và tải được cô lập trong từng nhánh.

Bảng 7.8. Ưu và nhược điểm của ba kiến trúc (tổng hợp lý thuyết, được kiểm chứng định lượng ở mục 7.6.3).
| Tiêu chí | Tập trung | Phi tập trung | Phân cấp |
|---|---|---|---|
| Chất lượng phân công | tối ưu toàn cục (biết hết) | tốt cục bộ, có thể kém toàn cục | tối ưu trong nhóm |
| Số thông điệp | ít nhất | nhiều nhất (phát cfp cho mọi agent) | trung bình |
| Điểm nghẽn | coordinator xử lý mọi thông điệp | không có | cấp trên và trưởng nhóm, nhẹ hơn |
| Chịu lỗi | coordinator hỏng thì cả hệ dừng | không có điểm hỏng đơn | hỏng một trưởng nhóm chỉ ảnh hưởng nhánh đó, cấp trên chuyển việc |
| Mở rộng | kém | tốt | tốt |
| Dễ thiết kế, kiểm soát, kiểm toán | dễ nhất | khó nhất (hành vi nổi) | trung bình |

### 7.6.2. Thiết lập mô phỏng

Mô-đun `tieuluan/ch7_agents/mas_sim.py` mô phỏng sự kiện rời rạc **cùng một bài toán** dưới ba kiến trúc. N hồ sơ đến cùng lúc, mỗi hồ sơ đi qua ba bước nối tiếp: **dự đoán nguy cơ** (agent loại P, thời gian chuẩn 1,0 đơn vị), **tra cứu tri thức** (loại K, 1,5), **soạn phản hồi** (loại R, 1,0); mỗi loại có k agent với tốc độ ngẫu nhiên trong [0,8; 1,2]. *Tập trung*: coordinator giao việc cho agent xong sớm nhất, xử lý **tuần tự** 2 thông điệp mỗi lần giao, mỗi thông điệp tốn {{v:ch7.mas.msg_cost}} đơn vị. *Phi tập trung*: agent quản lý của từng hồ sơ chạy Contract Net, chờ giá {{v:ch7.mas.bid_window}} đơn vị. *Phân cấp*: cấp trên chia hồ sơ luân phiên cho các trưởng nhóm, mỗi nhóm 2 agent mỗi loại. *Lỗi*: agent hỏng dừng hẳn ở thời điểm ngẫu nhiên; người giao việc chỉ biết khi quá hạn {{v:ch7.mas.grace}} đơn vị rồi giao lại; trưởng nhóm hỏng thì cấp trên phát hiện sau {{v:ch7.mas.leader_timeout}} đơn vị và chuyển hồ sơ sang nhóm khác. Ba kiến trúc nhận **đúng cùng** bộ agent và lịch hỏng (cùng seed). Bốn thước đo: thời gian hoàn thành toàn bộ, tổng số thông điệp, tải của nút điều phối bận nhất và tỉ lệ hồ sơ xử lý xong; mỗi cấu hình chạy {{v:ch7.mas.seeds}} seed (thí nghiệm quy mô: một nửa).

### 7.6.3. Kết quả

**Theo quy mô (không có lỗi).** Bảng 7.9 và Hình 7.4 tăng số agent từ {{v:ch7.mas.small_agents}} lên {{v:ch7.mas.big_agents}}, số bệnh nhân tăng tương ứng (10 bệnh nhân cho mỗi agent).

Bảng 7.9. Ba kiến trúc ở quy mô nhỏ nhất và lớn nhất (trung bình các seed; thời gian theo đơn vị mô phỏng; bốn mức quy mô ở Hình 7.4).
{{t:ch7.mas_scale}}

![Hình 7.4. Ba kiến trúc khi hệ thống lớn dần: (a) thời gian hoàn thành, (b) tổng số thông điệp, (c) số thông điệp mà nút điều phối bận nhất phải xử lý (b, c theo thang log).](../../../figures/tieuluan/ch7_agents/ch7_mas_scale.png){w=16}

Ở quy mô nhỏ, ba kiến trúc hoàn thành gần như cùng lúc (tập trung {{v:ch7.mas.cen.ms_small}}, phi tập trung {{v:ch7.mas.dec.ms_small}}, phân cấp {{v:ch7.mas.hie.ms_small}} đơn vị) vì nút thắt là năng lực của agent thực thi. Khi lên {{v:ch7.mas.big_agents}} agent và {{v:ch7.mas.big_patients}} bệnh nhân, coordinator tập trung phải xử lý {{v:ch7.mas.cen.load_big}} thông điệp một cách tuần tự và trở thành nút cổ chai: thời gian hoàn thành tăng lên {{v:ch7.mas.cen.ms_big}}, trong khi phi tập trung giữ ở {{v:ch7.mas.dec.ms_big}} và phân cấp {{v:ch7.mas.hie.ms_big}}. Cái giá của phi tập trung là thông điệp: {{v:ch7.mas.dec.msg_big}} so với {{v:ch7.mas.cen.msg_big}} của tập trung (gấp {{v:ch7.mas.msg_ratio_big}} lần), vì mỗi bước phát `cfp` tới mọi agent cùng loại; tải không biến mất mà dồn sang agent thực thi (nút bận nhất xử lý {{v:ch7.mas.dec.peak_big}} thông điệp). Phân cấp đứng giữa: số thông điệp chỉ nhỉnh hơn tập trung, tải được chia cho nhiều trưởng nhóm.

**Khi agent thực thi hỏng.** Bảng 7.10 và Hình 7.5 cho tỉ lệ agent hỏng từ 0 đến 75% (12 agent, 120 bệnh nhân).

Bảng 7.10. Ba kiến trúc khi một phần agent thực thi bị hỏng giữa chừng.
{{t:ch7.mas_fail}}

![Hình 7.5. Ảnh hưởng của agent thực thi hỏng: (a) tỉ lệ bệnh nhân được xử lý xong, (b) thời gian hoàn thành.](../../../figures/tieuluan/ch7_agents/ch7_mas_failures.png){w=15}

{{v:ch7.mas.fail_discussion}}

**Khi nút điều phối hỏng** (Bảng 7.11), khác biệt về chịu lỗi lộ rõ nhất.

Bảng 7.11. Kịch bản nút điều phối hỏng ở thời điểm ngẫu nhiên.
{{t:ch7.mas_coord}}

Coordinator tập trung hỏng làm cả hệ dừng: chỉ {{v:ch7.mas.cen.coord_done}} bệnh nhân được xử lý xong. Kiến trúc phân cấp hoàn thành {{v:ch7.mas.hie.coord_done}} nhờ cấp trên phát hiện trưởng nhóm im lặng và chuyển hồ sơ sang nhóm còn lại, đổi lại thời gian kéo dài ({{v:ch7.mas.hie.coord_ms}} so với {{v:ch7.mas.hie.ms0}} khi không lỗi). Phi tập trung không có nút điều phối chung; mất một agent quản lý hồ sơ chỉ mất đúng hồ sơ đó ({{v:ch7.mas.dec.coord_done}} hoàn thành).

Kết quả khớp với Bảng 7.8. Với Project 01 (một người dùng, bảy agent, vài chục thông điệp mỗi lần hội chẩn), kiến trúc tập trung hợp lý vì dễ kiểm soát và kiểm toán; dịch vụ sàng lọc nhiều cơ sở nên dùng phân cấp. Mô phỏng chưa tính độ trễ mạng và thời gian agent thực thi xử lý thông điệp, nên chi phí thực tế của phi tập trung còn cao hơn.

:::question 33
What is the difference between centralized, decentralized, and hierarchical multi-agent architectures? Discuss the advantages and disadvantages of each architecture. (Khác biệt giữa kiến trúc tập trung, phi tập trung và phân cấp; ưu nhược điểm.)
:::

:::answer
**Khác biệt (Hình 7.3).** *Tập trung*: một coordinator nắm trạng thái toàn cục và giao mọi việc. *Phi tập trung*: agent ngang hàng tự thương lượng (Contract Net, đấu giá) bằng thông tin cục bộ. *Phân cấp*: cây quản lý, cấp trên chia việc cho trưởng nhóm, trưởng nhóm điều phối nhóm nhỏ.

**Ưu nhược (Bảng 7.8).**
- *Tập trung*: + phân công tối ưu toàn cục, ít thông điệp, dễ kiểm soát; − nút cổ chai, điểm hỏng đơn, khó mở rộng.
- *Phi tập trung*: + không có điểm hỏng đơn, mở rộng tốt; − nhiều thông điệp, khó dự đoán, chỉ tối ưu cục bộ.
- *Phân cấp*: + chia tải, cô lập lỗi trong nhánh; − thêm độ trễ, nhóm không mượn được agent của nhau.

**Số liệu mô phỏng (mục 7.6.3).** Ở {{v:ch7.mas.big_agents}} agent, {{v:ch7.mas.big_patients}} bệnh nhân: thời gian hoàn thành tập trung {{v:ch7.mas.cen.ms_big}} (coordinator xử lý {{v:ch7.mas.cen.load_big}} thông điệp), phi tập trung {{v:ch7.mas.dec.ms_big}}, phân cấp {{v:ch7.mas.hie.ms_big}}; nhưng phi tập trung tốn {{v:ch7.mas.dec.msg_big}} thông điệp, gấp {{v:ch7.mas.msg_ratio_big}} lần tập trung. Khi nút điều phối hỏng: tập trung chỉ xong {{v:ch7.mas.cen.coord_done}} hồ sơ, phân cấp {{v:ch7.mas.hie.coord_done}}, phi tập trung {{v:ch7.mas.dec.coord_done}}.

**Lựa chọn.** Project 01 dùng tập trung vì quy mô nhỏ và cần kiểm soát an toàn; dịch vụ nhiều cơ sở nên dùng phân cấp.
:::

## 7.7. Giao tiếp và trao đổi thông tin giữa các agent

### 7.7.1. Giao tiếp bằng thông điệp: FIPA-ACL

Giao tiếp giữa agent dựa trên **lý thuyết hành động ngôn từ** (speech act): mỗi thông điệp không chỉ mang dữ liệu mà còn là một *hành động* (thông báo, yêu cầu, đề nghị, chấp nhận...). Chuẩn **FIPA-ACL** của tổ chức FIPA quy định cấu trúc thông điệp [@fipa2002acl] và thư viện 22 hành động giao tiếp (communicative act, còn gọi performative) có ngữ nghĩa hình thức [@fipa2002cal]. Một thông điệp gồm các trường chính: `performative` (loại hành động), `sender`, `receiver`, `content` (nội dung), `language` (ngôn ngữ biểu diễn nội dung), `ontology` (bộ từ vựng chung, ví dụ khái niệm của KG tiểu đường), `protocol`, `conversation-id` (gắn các thông điệp cùng một cuộc hội thoại), `reply-with` / `in-reply-to`. Mô-đun `tieuluan/ch7_agents/acl.py` cài lớp `ACLMessage` theo cấu trúc này.

Bảng 7.12. Một số performative của FIPA dùng trong chương.
| Performative | Ý nghĩa | Ví dụ trong bài toán tiểu đường |
|---|---|---|
| `inform` | thông báo một mệnh đề mà người gửi tin là đúng | Thủ thư tri thức báo "A1C ≥ 6,5% là tiêu chuẩn chẩn đoán" |
| `request` | yêu cầu người nhận thực hiện một hành động | coordinator yêu cầu agent dự đoán chấm nguy cơ cho hồ sơ |
| `agree` / `refuse` | đồng ý / từ chối thực hiện yêu cầu | agent tri thức từ chối câu hỏi ngoài phạm vi |
| `failure` | báo đã thử nhưng thất bại | cơ sở dữ liệu không phản hồi |
| `cfp` | kêu gọi đề nghị (call for proposals) | "ai tra cứu được hướng dẫn cho hồ sơ này?" |
| `propose` | đưa ra đề nghị (kèm điều kiện, giá) | "tôi xong lúc t = 3,2" |
| `accept-proposal` / `reject-proposal` | chấp nhận / từ chối đề nghị | giao việc cho agent xong sớm nhất |

### 7.7.2. Tri thức dùng chung: blackboard

Thay vì gửi thông điệp trực tiếp, các agent có thể ghi và đọc một **kho tri thức dùng chung**. Mô hình **blackboard** gồm một "bảng đen" chứa trạng thái lời giải từng phần, các nguồn tri thức chuyên môn theo dõi bảng và đóng góp khi có thể, và một bộ điều khiển quyết định ai được ghi tiếp [@nii1986blackboard]. Các agent không cần biết nhau (ghép lỏng), dễ thêm agent mới, nhưng bảng đen là tài nguyên dùng chung cần đồng bộ và kiểm soát quyền ghi. Trong Project 01, trạng thái hội chẩn đóng vai bảng đen mà Bác sĩ phản biện đọc để đối chiếu, còn Knowledge Graph của Chương 5 là tri thức dùng chung dài hạn, do agent Thủ thư tri thức đọc và cung cấp cho các agent khác.

### 7.7.3. Ủy thác nhiệm vụ và giao thức Contract Net

**Ủy thác (delegation)** là khi một agent giao một nhiệm vụ con cho agent khác và chờ kết quả. Ủy thác có thể **trực tiếp** (người giao biết chọn ai, dùng `request`) hoặc qua **thương lượng**. Giao thức **Contract Net** của Smith là cơ chế thương lượng kinh điển [@smith1980cnp], được FIPA chuẩn hóa [@fipa2002cnp]: (1) bên quản lý (manager) phát `cfp` mô tả nhiệm vụ và hạn trả lời; (2) các bên nhận (contractor) đánh giá năng lực, trả `propose` (hoặc `refuse`); (3) hết hạn, manager chọn đề nghị tốt nhất, gửi `accept-proposal` cho bên thắng và `reject-proposal` cho các bên còn lại; (4) bên thắng thực hiện và gửi `inform-done` (hoặc `failure`).

Bảng 7.13 là vết hội thoại ghi lại từ mô phỏng phi tập trung: bước 1 (dự đoán nguy cơ) của bệnh nhân 0 với ba agent dự đoán, một agent hỏng sau khi thắng thầu. Lượt chạy có tổng {{v:ch7.trace.n_total}} thông điệp cho hai bệnh nhân: {{v:ch7.trace.by_perf}}.

Bảng 7.13. Vết hội thoại Contract Net (FIPA-ACL) của bước 1, bệnh nhân 0, ghi từ mô phỏng; mọi thông điệp có `conversation-id` = case-0-step-1, thông điệp phát cùng lúc cho nhiều agent được gộp một dòng.
{{t:ch7.cnp_trace}}

![Hình 7.6. Biểu đồ tuần tự của vết ở Bảng 7.13: hai vòng Contract Net; vòng đầu agent thắng thầu hỏng nên không có inform-done, agent quản lý hồ sơ chờ quá hạn rồi phát cfp lại và chỉ các agent còn sống trả giá.](../../../figures/tieuluan/ch7_agents/ch7_cnp_sequence.png){w=10}

{{v:ch7.trace.discussion}}

### 7.7.4. Giao thức mới cho agent dùng LLM: MCP và A2A

Từ cuối 2024, hai giao thức mở định hình lại cách agent dùng LLM giao tiếp:

- **Model Context Protocol (MCP)**, Anthropic công bố tháng 11/2024 [@anthropic2024mcp], chuẩn hóa cách một ứng dụng/agent (host, qua client) kết nối tới **công cụ và nguồn dữ liệu** (server). Server công bố ba loại năng lực: *tools* (hàm có thể gọi), *resources* (dữ liệu đọc được), *prompts* (mẫu lời nhắc); thông điệp theo JSON-RPC 2.0 [@mcp2025spec]. Ví dụ: đóng gói truy vấn Cypher của Chương 5 thành một MCP server thì mọi agent hỗ trợ MCP đều gọi được.
- **Agent2Agent (A2A)**, Google công bố tháng 4/2025 [@google2025a2a] và chuyển cho Linux Foundation quản lý từ tháng 6/2025 [@lf2025a2a], chuẩn hóa giao tiếp **giữa các agent** của các nhà cung cấp khác nhau. Mỗi agent công bố một *Agent Card* (JSON mô tả năng lực, địa chỉ, cách xác thực); agent khách gửi *task* có vòng đời (đã gửi, đang làm, cần thêm thông tin, hoàn tất, thất bại), trao đổi *message* và nhận *artifact*; truyền qua HTTP với JSON-RPC, hỗ trợ luồng sự kiện cho việc dài.

Bảng 7.14. FIPA-ACL, MCP và A2A.
| Tiêu chí | FIPA-ACL (2002) | MCP (2024) | A2A (2025) |
|---|---|---|---|
| Quan hệ được chuẩn hóa | agent ↔ agent | agent/ứng dụng ↔ công cụ, dữ liệu | agent ↔ agent (khác nhà cung cấp) |
| Đơn vị giao tiếp | thông điệp có performative | lời gọi tool, đọc resource (JSON-RPC) | task có vòng đời, message, artifact |
| Ngữ nghĩa | hình thức (logic niềm tin, ý định) | mô tả bằng JSON Schema và văn bản | Agent Card mô tả kỹ năng |
| Khám phá đối tác | dịch vụ thư mục (Directory Facilitator) | cấu hình server ở host | Agent Card công khai |
| Tương ứng trong chương | `ACLMessage`, Contract Net | đóng gói truy vấn KG thành tool | ủy thác giữa các agent điều phối |

MCP và A2A bổ sung cho nhau: MCP là "dây nối" giữa một agent với công cụ của nó, A2A là "ngôn ngữ chung" giữa các agent. A2A kế thừa tư tưởng của FIPA (ủy thác có trạng thái, mô tả năng lực) nhưng bỏ ngữ nghĩa hình thức để dễ triển khai trên nền web.

:::question 34
Explain how agents can communicate and exchange information. Describe message-based communication, shared knowledge, and task delegation. (Agent giao tiếp và trao đổi thông tin thế nào: thông điệp, tri thức dùng chung, ủy thác nhiệm vụ.)
:::

:::answer
**Ba cơ chế.**

1. **Thông điệp**: dựa trên hành động ngôn từ; chuẩn FIPA-ACL có các trường `performative` (inform, request, cfp, propose, accept-proposal...), `sender`, `receiver`, `content`, `language`, `ontology`, `conversation-id` (Bảng 7.12; lớp `ACLMessage` của chương).
2. **Tri thức dùng chung**: agent ghi/đọc một kho chung (blackboard): ghép lỏng, dễ thêm agent nhưng cần đồng bộ quyền ghi. Trong Project 01, trạng thái hội chẩn và Knowledge Graph là tri thức dùng chung.
3. **Ủy thác nhiệm vụ**: giao việc trực tiếp (`request`) hoặc qua thương lượng **Contract Net**: `cfp` → `propose` → `accept-proposal`/`reject-proposal` → `inform-done`.

**Ví dụ (Bảng 7.13, Hình 7.6).** Agent quản lý hồ sơ bệnh nhân 0 phát `cfp` cho 3 agent dự đoán, nhận `propose` kèm thời điểm xong dự kiến, chấp nhận giá tốt nhất; agent thắng thầu hỏng nên không có `inform-done`, quá hạn thì đấu thầu lại và chỉ agent còn sống trả giá. Cả lượt chạy có {{v:ch7.trace.n_total}} thông điệp: {{v:ch7.trace.by_perf}}.

**Giao thức mới (Bảng 7.14).** MCP (Anthropic, 11/2024) chuẩn hóa agent ↔ công cụ/dữ liệu; A2A (Google, 4/2025, nay thuộc Linux Foundation) chuẩn hóa agent ↔ agent bằng Agent Card và task có vòng đời. Đánh đổi: phát thông điệp rộng tốn kém (gấp {{v:ch7.mas.msg_ratio_big}} lần ở quy mô lớn), tri thức dùng chung tiết kiệm nhưng cần kiểm soát truy cập.
:::

## 7.8. Quá trình quyết định Markov

### 7.8.1. Định nghĩa

Khi agent phải ra **chuỗi** quyết định trong môi trường ngẫu nhiên, quan sát được đầy đủ, bài toán được mô hình hóa bằng **quá trình quyết định Markov** (Markov Decision Process, MDP) [@puterman1994; @sutton2018rl]:

$$ \mathcal{M}=\langle\mathcal{S},\mathcal{A},P,R,\gamma\rangle,\quad P(s^{\prime}\mid s,a)=\Pr(s_{t+1}=s^{\prime}\mid s_t=s,a_t=a) $$ (7.3)

- **Không gian trạng thái 𝒮**: mọi tình huống agent có thể gặp. **Tính Markov**: trạng thái hiện tại chứa đủ thông tin để dự báo tương lai, không cần lịch sử.
- **Không gian hành động 𝒜**: các lựa chọn của agent (có thể phụ thuộc trạng thái).
- **Xác suất chuyển P(s′ | s, a)**: xác suất sang s′ khi ở s và làm a; với mỗi (s, a), tổng theo s′ bằng 1.
- **Hàm phần thưởng R(s, a)**: lợi ích tức thời (có thể âm là chi phí).
- **Hệ số chiết khấu γ ∈ [0, 1)**: phần thưởng nhận sau k bước có giá trị γᵏ lần phần thưởng hiện tại; γ nhỏ thì agent "thiển cận".
- **Chính sách π(a | s)**: quy tắc chọn hành động theo trạng thái (xác định hoặc ngẫu nhiên).

Mục tiêu là tìm chính sách tối đa **lợi tức** (return) kỳ vọng:

$$ G_t=r_{t+1}+\gamma r_{t+2}+\gamma^{2}r_{t+3}+\cdots=\sum_{k=0}^{\infty}\gamma^{k}r_{t+k+1} $$ (7.4)

Hàm giá trị V^π(s) là lợi tức kỳ vọng khi xuất phát từ s và theo π; nó thỏa **phương trình Bellman** [@bellman1957]:

$$ V^{\pi}(s)=\sum_{a}\pi(a\mid s)\left[R(s,a)+\gamma\sum_{s^{\prime}}P(s^{\prime}\mid s,a)\,V^{\pi}(s^{\prime})\right] $$ (7.5)

Hàm giá trị tối ưu V∗ và hàm giá trị hành động tối ưu Q∗ thỏa phương trình tối ưu Bellman; chính sách tối ưu chọn hành động có Q∗ lớn nhất:

$$ Q^{*}(s,a)=R(s,a)+\gamma\sum_{s^{\prime}}P(s^{\prime}\mid s,a)\max_{a^{\prime}}Q^{*}(s^{\prime},a^{\prime}),\qquad \pi^{*}(s)=\mathrm{arg\,max}_{a}\,Q^{*}(s,a) $$ (7.6)

**Value iteration** giải (7.6) bằng cách lặp toán tử Bellman từ V₀ = 0:

$$ V_{k+1}(s)=\max_{a}\left[R(s,a)+\gamma\sum_{s^{\prime}}P(s^{\prime}\mid s,a)\,V_{k}(s^{\prime})\right] $$ (7.7)

Toán tử này là ánh xạ co với hệ số γ theo chuẩn cực đại, nên Vₖ hội tụ về V∗ với tốc độ cấp số nhân, sai số giảm ít nhất γ lần mỗi vòng [@puterman1994].

### 7.8.2. MDP cho agent tư vấn lối sống người tiền tiểu đường

Mô-đun `tieuluan/ch7_agents/mdp.py` dựng một MDP nhỏ nhưng có ý nghĩa y khoa. Mỗi bước là **một năm**.

- **Trạng thái**: {{v:ch7.mdp.n_states}} trạng thái = 3 mức đường huyết theo HbA1c (bình thường < 5,7%; tiền tiểu đường nhẹ 5,7–5,9%; tiền tiểu đường nặng 6,0–6,4%, theo ngưỡng ADA [@ada2025standards]) × 2 nhóm BMI (< 30, ≥ 30); cộng một trạng thái kết thúc "đã mắc tiểu đường" (A1C ≥ 6,5%).
- **Hành động**: theo dõi định kỳ; tư vấn lối sống nhẹ; metformin; chương trình lối sống tích cực kiểu DPP (giảm 7% cân nặng, 150 phút vận động mỗi tuần).
- **Xác suất mắc tiểu đường mỗi năm** = nguy cơ nền theo mức đường huyết ({{v:ch7.mdp.base_inc}} ở người béo phì) × hệ số BMI (0,6 nếu BMI < 30) × nguy cơ tương đối của hành động. Nguy cơ nền của nhóm tiền tiểu đường nặng, béo phì lấy theo nhóm giả dược của nghiên cứu **Diabetes Prevention Program** (11,0 ca/100 người-năm; người tham gia có BMI trung bình 34); nguy cơ tương đối của metformin {{v:ch7.mdp.rr_met}} (7,8/11,0) và lối sống tích cực {{v:ch7.mdp.rr_life}} (4,8/11,0) cũng từ DPP [@dpp2002]. Mức nhẹ lấy 5%/năm, nằm trong khoảng 5–10%/năm mà tổng quan của Tabák và cộng sự báo cáo cho tiền tiểu đường [@tabak2012prediabetes].
- **Chuyển giữa các mức đường huyết và nhóm BMI** (nếu chưa mắc tiểu đường): Bảng 7.15. Các xác suất này và hệ số BMI là **giả định minh họa** có hướng hợp lý (can thiệp mạnh thì dễ cải thiện hơn), không ước lượng từ dữ liệu.
- **Phần thưởng**: tiện ích sức khỏe một năm (1,00 / 0,98 / 0,96 theo mức đường huyết, trừ 0,02 nếu béo phì) trừ chi phí/gánh nặng can thiệp; trạng thái "đã mắc tiểu đường" có tiện ích 0,80 mỗi năm, tức giá trị kết thúc 0,80/(1 − γ) = {{v:ch7.mdp.vterm}}. Hệ số chiết khấu γ = {{v:ch7.mdp.gamma}}. Các điểm tiện ích cũng là giả định.

Bảng 7.15. Tham số theo hành động (mỗi năm). Nguy cơ tương đối của metformin và lối sống tích cực từ DPP; các cột còn lại là giả định.
{{t:ch7.mdp_params}}

Kiểm tra hiệu chỉnh: với nhóm xuất phát "tiền tiểu đường nặng, BMI ≥ 30", mô hình cho tỉ lệ đã mắc tiểu đường sau 3 năm là {{v:ch7.mdp.inc3_monitor}} nếu chỉ theo dõi, {{v:ch7.mdp.inc3_met}} nếu dùng metformin và {{v:ch7.mdp.inc3_life}} nếu theo chương trình lối sống, so với 28,9%, 21,7% và 14,4% mà DPP công bố cho nhóm giả dược, metformin và lối sống [@dpp2002]. {{v:ch7.mdp.calib_text}}

### 7.8.3. Kết quả value iteration

Value iteration hội tụ (thay đổi lớn nhất < 10⁻⁸) sau {{v:ch7.mdp.vi_iter}} vòng; Hình 7.7a cho thấy sai số giảm theo đường thẳng trên thang log, đúng tốc độ γᵏ của ánh xạ co. Bảng 7.16 là V∗, Q∗ và chính sách tối ưu.

Bảng 7.16. Giá trị tối ưu V∗(s), Q∗(s, a) và chính sách π∗ tìm bằng value iteration; cột cuối là hành động mà Q-learning (seed 0, mục 7.9) chọn.
{{t:ch7.mdp_policy}}

Kết quả cho thấy {{v:ch7.mdp.policy_text}}. Điều này khớp với khuyến cáo lâm sàng giới thiệu người tiền tiểu đường tới chương trình thay đổi lối sống tích cực. Cột chênh lệch giữa hành động tốt nhất và nhì cho thấy mức "chắc chắn" của quyết định: ở trạng thái {{v:ch7.mdp.hard_state}}, hai hành động gần như tương đương (chênh {{v:ch7.mdp.hard_gap}}), nên quyết định ở đây nhạy với giả định chi phí. Bảng 7.17 kiểm tra điều đó bằng cách thay đổi chi phí của chương trình lối sống tích cực.

Bảng 7.17. Chính sách tối ưu khi thay đổi chi phí/gánh nặng của chương trình lối sống tích cực (các tham số khác giữ nguyên).
{{t:ch7.mdp_sens}}

{{v:ch7.mdp.sens_text}}

![Hình 7.7. Hội tụ của value iteration và Q-learning: (a) thay đổi lớn nhất của V giữa hai vòng lặp (thang log); (b) sai số lớn nhất của bảng Q học được so với Q∗ (thang log); (c) mất mát giá trị lớn nhất khi dùng chính sách đang học thay cho π∗. Đường mảnh: từng seed; đường đậm: trung bình.](../../../figures/tieuluan/ch7_agents/ch7_mdp_convergence.png){w=16}

:::question 36
Describe the Markov Decision Process (MDP). Explain the state space, action space, transition probability, reward function, and policy. (MDP là gì? Giải thích không gian trạng thái, hành động, xác suất chuyển, hàm phần thưởng và chính sách.)
:::

:::answer
**Định nghĩa.** MDP là mô hình toán của bài toán ra chuỗi quyết định trong môi trường ngẫu nhiên: bộ năm ⟨𝒮, 𝒜, P, R, γ⟩ (công thức 7.3), thỏa tính Markov (tương lai chỉ phụ thuộc trạng thái hiện tại và hành động).

- **Không gian trạng thái 𝒮**: mọi tình huống. Ví dụ của chương: 3 mức HbA1c × 2 nhóm BMI = {{v:ch7.mdp.n_states}} trạng thái, cộng trạng thái kết thúc "đã mắc tiểu đường".
- **Không gian hành động 𝒜**: theo dõi, tư vấn nhẹ, metformin, chương trình lối sống tích cực.
- **Xác suất chuyển P(s′ | s, a)**: ví dụ ở tiền tiểu đường nặng, béo phì, không can thiệp thì 11%/năm mắc tiểu đường; metformin nhân nguy cơ với {{v:ch7.mdp.rr_met}}, lối sống với {{v:ch7.mdp.rr_life}} (số liệu DPP, NEJM 2002).
- **Hàm phần thưởng R(s, a)**: tiện ích sức khỏe một năm trừ gánh nặng can thiệp.
- **Hệ số chiết khấu γ** = {{v:ch7.mdp.gamma}}: lợi tức G = Σ γᵏ r (7.4).
- **Chính sách π(a | s)**: quy tắc chọn hành động theo trạng thái; π∗ tối đa lợi tức kỳ vọng.

**Giải.** Hàm giá trị thỏa phương trình Bellman (7.5); Q∗(s,a) = R(s,a) + γ Σ P(s′|s,a) max Q∗(s′,a′) và π∗(s) = arg max Q∗(s,a) (7.6). Value iteration lặp Vₖ₊₁(s) = maxₐ[R(s,a) + γ Σ P(s′|s,a)·Vₖ(s′)] (7.7); vì là ánh xạ co hệ số γ nên hội tụ, ở đây sau {{v:ch7.mdp.vi_iter}} vòng (Hình 7.7a).

**Kết quả (Bảng 7.16).** Value iteration cho thấy {{v:ch7.mdp.policy_text}}. Theo mô hình, chính sách này giảm tỉ lệ mắc tiểu đường sau 10 năm của nhóm tiền tiểu đường nặng, béo phì từ {{v:ch7.mdp.inc10_monitor}} (chỉ theo dõi) xuống {{v:ch7.mdp.inc10_opt}} (Bảng 7.18).
:::

## 7.9. Học tăng cường

### 7.9.1. Khái niệm

Value iteration cần biết P và R. Trong thực tế agent thường **không biết** mô hình môi trường; nó phải học qua thử và sai. **Học tăng cường** (Reinforcement Learning, RL) là lĩnh vực nghiên cứu cách agent học chính sách tối đa phần thưởng tích lũy thông qua **tương tác** với môi trường [@sutton2018rl]. Các khái niệm của RL chính là các thành phần của MDP nhìn từ phía agent: **môi trường** nhận hành động và trả về **trạng thái** mới sₜ₊₁ cùng **phần thưởng** rₜ₊₁ (tín hiệu số tức thời, cách duy nhất người thiết kế "nói" với agent mục tiêu là gì); agent chọn **hành động** aₜ theo **chính sách** π, chính là thứ được học. Vòng học: quan sát sₜ → chọn aₜ → nhận rₜ₊₁, sₜ₊₁ → cập nhật π → lặp lại. Hai khó khăn đặc trưng: **phần thưởng trễ** (lợi ích của chương trình lối sống chỉ thấy sau nhiều năm, phải gán công lao ngược về các quyết định trước) và **khám phá – khai thác** (exploration–exploitation): luôn chọn hành động tốt nhất hiện biết thì không bao giờ phát hiện hành động tốt hơn. Chiến lược ε-greedy chọn ngẫu nhiên với xác suất ε, còn lại chọn hành động có giá trị ước lượng cao nhất.

### 7.9.2. Q-learning

**Q-learning** [@watkins1992q] học trực tiếp Q∗ mà không cần P, R. Sau mỗi bước (s, a, r, s′), giá trị Q(s, a) được kéo về phía **mục tiêu TD** r + γ maxₐ′ Q(s′, a′), chính là vế phải của (7.6) nhưng dùng một mẫu thay cho kỳ vọng:

$$ Q(s,a)\leftarrow Q(s,a)+\alpha\left[r+\gamma\,\max_{a^{\prime}}Q(s^{\prime},a^{\prime})-Q(s,a)\right] $$ (7.8)

Với tốc độ học α giảm dần thỏa Σα = ∞, Σα² < ∞ và mọi cặp (s, a) được thăm vô hạn lần, Q hội tụ về Q∗ với xác suất 1 [@watkins1992q]. Q-learning là thuật toán **off-policy**: hành vi khám phá theo ε-greedy nhưng mục tiêu dùng max, tức học chính sách tham lam. Khi không gian trạng thái lớn, bảng Q được thay bằng mạng nơ-ron (Deep Q-Network [@mnih2015dqn]); RL cũng là thành phần cốt lõi của AlphaGo [@silver2016], của tinh chỉnh LLM theo phản hồi con người (RLHF [@ouyang2022rlhf]) và của các mô hình suy luận như DeepSeek-R1 [@deepseek2025].

### 7.9.3. Thực nghiệm: Q-learning học lại chính sách tối ưu

Agent Q-learning **không được biết** P và R; nó chỉ tương tác với bộ mô phỏng MDP ở mục 7.8.2. Mỗi tập (episode) bắt đầu ở một trạng thái ngẫu nhiên, kết thúc khi mắc tiểu đường hoặc sau 60 năm; ε = 0,2; α = 1/(1 + n(s,a))⁰·⁷ với n(s,a) là số lần đã thử cặp đó; {{v:ch7.ql.episodes}} tập, {{v:ch7.ql.seeds}} seed. Vì đã có Q∗ từ value iteration nên có thể đo chính xác tiến độ học (Hình 7.7b–c).

Sau {{v:ch7.ql.episodes}} tập, sai số lớn nhất |Q − Q∗| trung bình là {{v:ch7.ql.err}}; chính sách học được trùng π∗ ở {{v:ch7.ql.match}} số trạng thái ({{v:ch7.ql.exact}}/{{v:ch7.ql.seeds}} seed trùng hoàn toàn). {{v:ch7.ql.discussion}}

Bảng 7.18 so sánh các chính sách trên cùng MDP (giá trị tính chính xác bằng cách giải hệ phương trình Bellman tuyến tính của từng chính sách; tỉ lệ mắc tiểu đường mô phỏng trên 20.000 người).

Bảng 7.18. So sánh chính sách trên MDP tư vấn lối sống.
{{t:ch7.mdp_compare}}

Agent Huấn luyện viên của Project 01 (`project01/mas/rl.py`) dùng cùng công thức (7.8) ở thang giờ trong ngày (bảy hành động ăn/vận động, phần thưởng theo vùng đường huyết 70–180 mg/dL); MDP của chương bổ sung góc nhìn dài hạn và có lời giải chính xác để kiểm chứng thuật toán học.

:::question 35
What is Reinforcement Learning? Explain the concepts of state, action, reward, policy, and environment. How can an agent learn through interaction? (Học tăng cường là gì? Trạng thái, hành động, phần thưởng, chính sách, môi trường; agent học qua tương tác thế nào?)
:::

:::answer
**Định nghĩa.** Học tăng cường là cách agent học **chính sách** tối đa phần thưởng tích lũy G = Σ γᵏ r (7.4) bằng **thử và sai** trong môi trường, không cần nhãn đúng/sai cho từng quyết định (Sutton–Barto).

- **Môi trường**: hệ thống nhận hành động, trả trạng thái mới và phần thưởng (ví dụ: tiến triển đường huyết của người tiền tiểu đường qua từng năm).
- **Trạng thái s**: điều agent quan sát (mức HbA1c, nhóm BMI).
- **Hành động a**: lựa chọn (theo dõi, tư vấn nhẹ, metformin, lối sống tích cực).
- **Phần thưởng r**: tín hiệu số tức thời (tiện ích sức khỏe trừ chi phí); cách duy nhất để nói với agent mục tiêu.
- **Chính sách π(s)**: thứ được học, ánh xạ trạng thái → hành động.

**Học qua tương tác.** Vòng lặp: quan sát s → chọn a (ε-greedy: thỉnh thoảng thử ngẫu nhiên để khám phá) → nhận r, s′ → cập nhật. Q-learning cập nhật Q(s,a) ← Q(s,a) + α[r + γ max Q(s′,a′) − Q(s,a)] (7.8), học Q∗ mà không cần biết xác suất chuyển; sau đó π(s) = arg max Q(s,a).

**Thực nghiệm của chương.** Agent chỉ tương tác với bộ mô phỏng MDP (không biết P, R). Sau {{v:ch7.ql.episodes}} tập, chính sách học được trùng chính sách tối ưu (value iteration) ở {{v:ch7.ql.match}} số trạng thái; mất mát giá trị còn {{v:ch7.ql.loss}} ({{v:ch7.ql.loss_pct}} giá trị trung bình). Các trạng thái bị chọn khác π∗ là nơi hai hành động gần như tương đương (chênh Q∗ chỉ {{v:ch7.mdp.hard_gap}}), nên sai lệch hầu như không làm giảm kết quả (Hình 7.7, Bảng 7.16). Project 01 dùng cùng thuật toán cho agent Huấn luyện viên lập lịch ăn uống, vận động theo giờ.
:::

## 7.10. Mô hình tin cậy trong hệ đa agent

### 7.10.1. Vì sao cần tin cậy

Trong MAS **mở** (agent của nhiều bên, gia nhập hoặc rời đi bất kỳ lúc nào), không thể giả định mọi agent đều trung thực và có năng lực như nhau; agent điều phối cần ước lượng định lượng độ đáng tin của từng đối tác: **mô hình tin cậy tính toán** (computational trust). Các mô hình kinh điển dùng hai nguồn thông tin: **kinh nghiệm trực tiếp** từ các lần tương tác trước, và **uy tín** (reputation) do agent khác chia sẻ; mô hình FIRE của Huynh, Jennings và Shadbolt là một ví dụ tích hợp nhiều nguồn [@huynh2006fire]. Vấn đề khó là chính người chia sẻ uy tín có thể nói dối.

Nhóm nghiên cứu của **Nguyễn Mạnh Hùng và Trần Đình Quế** (Học viện Công nghệ Bưu chính Viễn thông) đã phát triển một chuỗi mô hình giải quyết các vấn đề này: mô hình tin cậy **kết hợp** kinh nghiệm và tham chiếu bằng các toán tử tổng hợp có trọng số [@nguyen2013trust]; cơ chế giúp agent **đánh giá độ đáng tin của người giới thiệu** khi một số người giới thiệu là kẻ nói dối [@nguyen2012liars; @nguyen2015liarsref]; và cơ chế **khởi tạo tin cậy cho thành viên mới** dựa trên độ tương tự hồ sơ [@nguyen2014propagation; @nguyen2015newmember]. Các mô hình này đặt trong khung tổ chức MAS mở dựa trên vai trò của Trần Đình Quế [@tran2010roles].

### 7.10.2. Các công thức của mô hình

Ký hiệu Eᵢⱼ, Rᵢⱼ, Sᵢⱼ, Tᵢⱼ lần lượt là tin cậy kinh nghiệm, tin cậy tham chiếu (uy tín), tin cậy tương tự và tin cậy tổng hợp của agent i về agent j, đều thuộc [0, 1] [@nguyen2015newmember].

**Tin cậy kinh nghiệm (trực tiếp).** Gọi Uᵢⱼ là tập giao dịch đã có giữa i và j, tᵢⱼᵏ ∈ [0, 1] là độ tin cậy mà i đánh giá cho giao dịch gần nhất thứ k:

$$ E_{ij}=\sum_{k=1}^{|U_{ij}|}t_{ij}^{k}\,w_{k},\quad w_{k_1}\geq w_{k_2}\ \mathrm{khi}\ k_1<k_2,\quad \sum_{k}w_{k}=1 $$ (7.9)

Trọng số giảm dần từ giao dịch mới nhất về cũ nhất: giao dịch càng gần đây càng quan trọng. Tác giả đề xuất tính véc-tơ trọng số bằng lượng từ ngôn ngữ đơn điệu giảm đều (RDM quantifier) của Zadeh.

**Tin cậy tham chiếu (gián tiếp, uy tín).** Gọi Vᵢⱼ là tập agent mà i quen và đã từng giao dịch với j; mỗi agent l ∈ Vᵢⱼ chia sẻ tin cậy kinh nghiệm Eₗⱼ của mình:

$$ R_{ij}=\frac{1}{|V_{ij}|}\sum_{l\in V_{ij}}E_{lj}\quad(R_{ij}=0\ \mathrm{khi}\ V_{ij}=\emptyset) $$ (7.10)

Công thức (7.10) giả định người giới thiệu trung thực. Bài ICCCI 2012 bỏ giả định này: agent i đánh giá **độ đáng tin của từng người giới thiệu** rồi chỉ tin lời giới thiệu theo mức đó, để kẻ nói dối không làm sai lệch uy tín [@nguyen2012liars].

**Tin cậy tương tự (cho thành viên mới).** Khi j mới gia nhập, i chưa có kinh nghiệm và chưa ai biết j. Bài VJCS 2015 suy tin cậy từ độ tương tự hồ sơ sₖⱼ giữa j và các agent k mà i đã quen, qua một hàm tin cậy tương tự STF, ví dụ f(e, s) = max(e − |e − e·s|, 0) = e·s, rồi lấy trung bình có trọng số theo số giao dịch nₖ giữa i và k:

$$ S_{ij}=\frac{\sum_{k\in O}n_{k}\,f(E_{ik},s_{kj})}{\sum_{k\in O}n_{k}} $$ (7.11)

**Tin cậy tổng hợp.** Ba thành phần được kết hợp tuyến tính:

$$ T_{ij}=w_{e}E_{ij}+w_{r}R_{ij}+w_{s}S_{ij},\qquad w_{e}+w_{r}+w_{s}=1 $$ (7.12)

Trong thực nghiệm thương mại điện tử của bài VJCS 2015, mô hình có tin cậy tương tự cho chất lượng hàng mua trung bình 77,8% ngay ở lần mua đầu, so với 51,9% của mô hình chỉ dùng kinh nghiệm và uy tín [@nguyen2015newmember].

### 7.10.3. Cài đặt và kịch bản mô phỏng

Mô-đun `tieuluan/ch7_agents/trust.py` cài các công thức (7.9), (7.10), (7.12) (với wₛ = 0, vì kịch bản không có thành viên mới) và cơ chế đánh giá người giới thiệu. Những chi tiết bài báo để người thiết kế chọn được chương cụ thể hóa như sau:

- trọng số giao dịch giảm theo cấp số nhân trên {{v:ch7.trust.window}} giao dịch gần nhất, ρ = {{v:ch7.trust.rho}} (thỏa điều kiện của 7.9); trọng số kinh nghiệm tăng theo số giao dịch nᵢⱼ với κ = {{v:ch7.trust.kappa}}: chưa quen thì dựa vào uy tín, quen rồi thì dựa vào kinh nghiệm:

$$ w_{k}=\frac{\rho^{k-1}}{\sum_{m}\rho^{m-1}},\qquad w_{e}=\frac{n_{ij}}{n_{ij}+\kappa},\qquad w_{r}=1-w_{e} $$ (7.13)

- độ đáng tin cₗ của người giới thiệu l được đo bằng độ lệch giữa điều l báo và kinh nghiệm của chính i trên tập K các agent mà i đã có ít nhất 3 giao dịch; tin cậy tham chiếu trở thành trung bình có trọng số cₗ thay cho trung bình đều của (7.10):

$$ c_{l}=\max\left(0,\ 1-\frac{2}{|K|}\sum_{j\in K}\left|E_{lj}-E_{ij}\right|\right),\qquad R_{ij}=\frac{\sum_{l}c_{l}\,E_{lj}}{\sum_{l}c_{l}} $$ (7.14)

Công thức (7.14) là cách hiện thực ý tưởng của bài ICCCI 2012 do chương chọn, không phải công thức nguyên văn của bài. Một người giới thiệu báo ngược hoàn toàn (1 − E) có độ lệch trung bình lớn nên cₗ về gần 0; người trung thực chỉ lệch do nhiễu mẫu nên giữ cₗ cao.

**Kịch bản.** Agent điều phối (tương tự Bác sĩ trưởng của Project 01) mỗi ca chỉ hỏi được 3 trong 8 agent tư vấn câu "bệnh nhân này có nguy cơ cao không?" rồi quyết định bằng bỏ phiếu có trọng số max(T − 0,5; 0). Năm agent trung thực A1–A5 có độ chính xác 0,85; 0,80; 0,75; 0,70; 0,65. Hai agent **nói dối** L1, L2 trả lời đúng chỉ 25% và 30%. Agent **chiến lược** S1 đúng 90% trong 150 ca đầu để gây dựng uy tín, rồi chuyển sang đúng 10%. Sau mỗi ca, kết quả xét nghiệm cho biết ai đúng (tᵏ = 1) ai sai (tᵏ = 0). Năm phòng khám khác chia sẻ tin cậy kinh nghiệm của họ; xét hai kịch bản: cả năm trung thực, và ba trong năm phòng khám **báo ngược** (1 − E). Agent chọn 3 agent có T cao nhất, khám phá ngẫu nhiên với xác suất {{v:ch7.trust.eps}}. Năm phương pháp được so trên cùng chuỗi ca bệnh, {{v:ch7.trust.seeds}} seed, 300 ca.

### 7.10.4. Kết quả

Bảng 7.19. Độ chính xác quyết định của agent điều phối theo giai đoạn (trung bình {{v:ch7.trust.seeds}} seed).
{{t:ch7.trust_phases}}

![Hình 7.8. Độ chính xác quyết định theo thời gian (trung bình trượt 15 ca) của năm phương pháp, khi người giới thiệu trung thực (trái) và khi 3/5 người giới thiệu nói dối (phải); đường đứt: S1 bắt đầu nói dối.](../../../figures/tieuluan/ch7_agents/ch7_trust_accuracy.png){w=16}

![Hình 7.9. Bên trong mô hình đầy đủ ở kịch bản có người giới thiệu nói dối: (a) tin cậy tổng hợp T về bốn agent tư vấn; (b) độ đáng tin cₗ mà agent điều phối gán cho người giới thiệu trung thực và nói dối.](../../../figures/tieuluan/ch7_agents/ch7_trust_values.png){w=16}

{{v:ch7.trust.discussion}}

Kết quả minh họa ba ý của mô hình Nguyễn – Trần: (1) tin cậy, dù chỉ dựa trên kinh nghiệm, đã cải thiện rõ quyết định so với hỏi ngẫu nhiên và bỏ phiếu đều, vì agent nói dối bị loại khỏi tập được hỏi; (2) uy tín từ agent khác hữu ích nhất ở giai đoạn khởi đầu lạnh nhưng chỉ khi người giới thiệu trung thực, nên cơ chế đánh giá người giới thiệu là cần thiết trong MAS mở; (3) trọng số giảm dần theo thời gian của (7.9) giúp phát hiện agent đổi hành vi. Trong Project 01 các agent do cùng một nhóm phát triển nên chưa cần mô hình tin cậy; khi mở rộng sang nhiều nguồn dự đoán hoặc nhiều cơ sở y tế chia sẻ đánh giá, đây là cơ chế cần bổ sung.

## 7.11. Thách thức khi phát triển hệ đa agent

Phần lớn thách thức đã xuất hiện trong các thực nghiệm của chương. **Phối hợp**: tránh trùng việc, tranh chấp tài nguyên, bế tắc; phối hợp tập trung dễ nhưng thành nút cổ chai, phi tập trung khó dự đoán (mục 7.6). **Giao tiếp**: cần ngôn ngữ và ontology chung (FIPA-ACL, MCP, A2A); số thông điệp tăng nhanh theo số agent; thông điệp ngôn ngữ tự nhiên giữa các agent LLM dễ bị hiểu sai hoặc bỏ sót. **Quyết định mâu thuẫn**: giải bằng luật ưu tiên (luật an toàn của Project 01 luôn thắng), bỏ phiếu có trọng số tin cậy (mục 7.10), thương lượng, hoặc agent phản biện tranh luận có giới hạn số vòng. Hai thách thức sau cần phân tích thêm vì đặc biệt quan trọng với agent dùng LLM.

**Độ tin cậy (reliability).** Agent có thể hỏng, trả lời chậm hoặc sai. Biện pháp: timeout và giao lại việc (mục 7.6), dự phòng, cô lập lỗi theo nhánh. Với agent LLM, nghiên cứu MAST của Cemri và cộng sự phân tích hơn 1.600 vết thực thi của 7 khung MAS phổ biến và đưa ra phân loại 14 dạng lỗi thuộc ba nhóm: **lỗi đặc tả và thiết kế hệ** (vai trò mơ hồ, không tuân thủ đặc tả), **lệch pha giữa các agent** (bỏ qua ý kiến agent khác, giấu thông tin, lạc đề) và **lỗi kiểm chứng, kết thúc** (dừng sớm, kiểm tra không đầy đủ hoặc sai) [@cemri2025mast]. Nhiều lỗi trong số đó là lỗi tổ chức chứ không phải lỗi năng lực của mô hình, nên thiết kế vai trò, giao thức và bước kiểm chứng quan trọng ngang với chọn mô hình tốt.

**Bảo mật.** Agent trong MAS mở có thể độc hại hoặc bị chiếm quyền. Với agent LLM, mối đe dọa hàng đầu là **prompt injection**, đứng đầu danh sách OWASP Top 10 cho ứng dụng LLM 2025 [@owasp2025llm]. Dạng **gián tiếp** đặc biệt nguy hiểm trong MAS: chỉ dẫn độc hại nằm trong tài liệu, trang web hoặc **đầu ra của agent khác** mà một agent đọc vào, rồi lan truyền dọc chuỗi agent [@greshake2023injection]. Biện pháp: coi mọi nội dung từ agent khác là dữ liệu chứ không phải lệnh; cấp quyền tối thiểu cho công cụ; xác thực agent (Agent Card trong A2A); mô hình tin cậy để giảm ảnh hưởng của agent cung cấp thông tin sai (mục 7.10).

**Đánh giá hiệu năng.** Hành vi của MAS là hành vi **nổi** (emergent), không suy ra được từ đánh giá từng agent; cần đo cả từng agent lẫn toàn hệ (tỉ lệ hoàn thành, thời gian, số thông điệp, chi phí), trong nhiều kịch bản lỗi, nhiều seed, như cách mục 7.6 và 7.10 đã làm.

:::question 38
Explain the main challenges in developing a Multi-Agent System. Discuss coordination, communication, conflicting decisions, reliability, security, and performance evaluation. (Các thách thức chính khi phát triển MAS.)
:::

:::answer
1. **Phối hợp**: tránh trùng việc, tranh chấp, bế tắc. Ở {{v:ch7.mas.big_agents}} agent, coordinator tập trung xử lý {{v:ch7.mas.cen.load_big}} thông điệp và thời gian hoàn thành lên {{v:ch7.mas.cen.ms_big}} so với {{v:ch7.mas.dec.ms_big}} của phi tập trung.
2. **Giao tiếp**: cần ngôn ngữ, ontology, giao thức chung (FIPA-ACL, MCP, A2A); chi phí tăng theo số agent (phi tập trung gấp {{v:ch7.mas.msg_ratio_big}} lần thông điệp); thông điệp ngôn ngữ tự nhiên giữa agent LLM dễ hiểu sai.
3. **Quyết định mâu thuẫn**: luật ưu tiên (luật an toàn của Project 01 luôn thắng), bỏ phiếu theo trọng số tin cậy, thương lượng, agent phản biện tranh luận có giới hạn vòng.
4. **Độ tin cậy**: cần timeout, giao lại việc, dự phòng, cô lập lỗi; coordinator tập trung hỏng thì chỉ {{v:ch7.mas.cen.coord_done}} hồ sơ xong, phân cấp vẫn xong {{v:ch7.mas.hie.coord_done}}. MAST (NeurIPS 2025) phân loại 14 dạng lỗi của MAS dùng LLM thành ba nhóm: đặc tả/thiết kế, lệch pha giữa agent, kiểm chứng/kết thúc.
5. **Bảo mật**: agent độc hại hoặc nói dối, **prompt injection** gián tiếp lan qua đầu ra của agent khác (OWASP LLM01:2025); biện pháp: coi đầu ra agent khác là dữ liệu, quyền tối thiểu, xác thực agent, mô hình tin cậy. Khi 3/5 người giới thiệu nói dối, tin cậy kết hợp có đánh giá người giới thiệu đạt {{v:ch7.trust.liars.combo_full.all}} độ chính xác, so với {{v:ch7.trust.liars.random.all}} khi không dùng tin cậy.
6. **Đánh giá hiệu năng**: hành vi nổi, phải đo cả từng agent lẫn toàn hệ, nhiều kịch bản lỗi, nhiều seed, so với baseline.
:::

## 7.12. Giới hạn

- MDP tư vấn lối sống chỉ có 6 trạng thái; nguy cơ tiến triển và hiệu quả của metformin, lối sống lấy từ DPP, nhưng các xác suất chuyển giữa các mức, giảm cân, điểm tiện ích và chi phí là giả định. Chính sách tìm được minh họa phương pháp, **không phải khuyến cáo lâm sàng**.
- Mô phỏng ba kiến trúc bỏ qua độ trễ mạng và chi phí xử lý thông điệp ở agent thực thi; lỗi chỉ có dạng dừng hẳn, chưa có agent trả kết quả sai.
- Mô hình tin cậy dùng độ tin cậy giao dịch nhị phân (đúng/sai) và giả định kết quả xét nghiệm về ngay sau mỗi ca; công thức đánh giá người giới thiệu là cách hiện thực do chương chọn. Thành phần tin cậy tương tự (7.11) mới được trình bày, chưa đưa vào mô phỏng.
- Các agent trong thực nghiệm là chương trình Python xác định, không dùng LLM; các vấn đề riêng của agent LLM (ảo giác, prompt injection) được phân tích từ tài liệu, chưa đo trực tiếp.

## 7.13. Tiểu kết chương

Chương đã trình bày agent thông minh từ định nghĩa, mô tả PEAS và các loại môi trường, qua năm kiểu kiến trúc, BDI và agent dùng LLM, tới hệ đa agent với vai trò, giao tiếp, phối hợp, hợp tác và phân công. Bốn thực nghiệm nhỏ, tái lập được cho thấy: value iteration giải chính xác MDP tư vấn lối sống, chỉ ra chương trình lối sống tích cực là lựa chọn tối ưu cho người tiền tiểu đường dưới các giả định đã nêu, và Q-learning học lại gần đúng chính sách đó chỉ từ tương tác; ba kiến trúc MAS đánh đổi rõ ràng giữa số thông điệp, điểm nghẽn và khả năng chịu lỗi; giao thức Contract Net tự phục hồi khi agent thắng thầu hỏng; và mô hình tin cậy kết hợp của Nguyễn Mạnh Hùng – Trần Đình Quế giúp agent điều phối giữ quyết định đúng khi có agent và người giới thiệu nói dối. Các kết quả này cung cấp cơ sở lý thuyết và định lượng cho thiết kế hệ đa agent tiểu đường của Project 01.
