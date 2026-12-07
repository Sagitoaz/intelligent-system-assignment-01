"""Sinh và chạy notebook Chương 7: notebooks/tieuluan/ch7_agent_mas.ipynb

Notebook chạy lại phiên bản nhỏ của từng thực nghiệm (vài giây mỗi ô) và nạp kết quả đầy đủ đã lưu ở
results/tieuluan/ch7_agents/ (do experiments.py tạo). Không cần Neo4j, GPU hay mạng.
Chạy:  python -m tieuluan.ch7_agents.build_notebook
"""

from __future__ import annotations

from common.paths import ROOT
from tieuluan.common.notebook import build_notebook

OUT = ROOT / "notebooks" / "tieuluan" / "ch7_agent_mas.ipynb"

CELLS = [
    ("md", """
# Chương 7 – Tác tử thông minh và hệ đa tác tử

Notebook đi lại bốn thực nghiệm của Chương 7 theo thứ tự trong báo cáo. Mỗi ô mã có một ô giải thích đứng trước.

| Phần | Nội dung | Câu hỏi thi |
|---|---|---|
| 1 | Thông điệp FIPA-ACL và một vòng Contract Net | 32, 34 |
| 2 | Ba kiến trúc MAS: tập trung, phi tập trung, phân cấp | 31, 33, 38 |
| 3 | MDP tư vấn lối sống người tiền tiểu đường, value iteration | 29, 30, 36 |
| 4 | Q-learning học lại chính sách từ tương tác | 35, 37 |
| 5 | Mô hình tin cậy Nguyễn Mạnh Hùng – Trần Đình Quế khi có agent nói dối | 32, 38 |

Toàn bộ mã nằm trong gói `tieuluan/ch7_agents/` (chỉ dùng Python và NumPy). Chọn *Kernel → Restart Kernel and Run All*.
"""),
    ("md", """
## 1. Thông điệp FIPA-ACL – câu 34

Một thông điệp FIPA-ACL gồm **performative** (loại hành động giao tiếp: `cfp` = mời chào giá, `propose` = trả giá,
`accept-proposal`, `reject-proposal`, `inform-done`...), người gửi, người nhận, nội dung và `conversation_id` để ghép
các thông điệp cùng một cuộc hội thoại. Ô dưới tạo một thông điệp, rồi chạy mô phỏng phi tập trung nhỏ
(2 bệnh nhân, mỗi loại 3 agent, một agent dự đoán hỏng giữa chừng) và in vết Contract Net của bước 1, bệnh nhân 0.
"""),
    ("code", """
import pandas as pd
from tieuluan.ch7_agents.acl import ACLMessage, MessageLog
from tieuluan.ch7_agents.mas_sim import Config, run_decentralized

msg = ACLMessage("cfp", "case-0", "predictor-1", {"task": "predict-risk", "deadline": 0.1}, "case-0-step-1")
print(msg)

log = MessageLog(keep=True)                     # keep=True: lưu cả nội dung để in vết
run_decentralized(Config(n_per_type=3, n_patients=2, crash_fraction=0.12, seed=5), log)
trace = pd.DataFrame([m.as_row() for m in log.messages])
step1 = trace[trace.conversation_id == "case-0-step-1"][["time", "performative", "sender", "receiver", "content"]]
print("Tổng số thông điệp:", len(trace), "| theo loại:", trace.performative.value_counts().to_dict())
step1.round(3)
"""),
    ("md", """
Đọc vết: vòng đầu agent quản lý hồ sơ chấp nhận agent trả giá tốt nhất; agent này hỏng nên không có `inform-done`.
Quá hạn (thời điểm xong dự kiến + 1 đơn vị), agent quản lý phát `cfp` lần hai, chỉ agent còn sống trả giá.

## 2. Ba kiến trúc MAS – câu 31, 33, 38

Cùng bài toán sàng lọc (mỗi hồ sơ qua 3 bước: dự đoán → tra cứu tri thức → phản hồi), cùng bộ agent và cùng lịch hỏng,
chỉ khác cách tổ chức. Ô dưới chạy nhanh 10 seed cho ba kịch bản: không lỗi, 25% agent thực thi hỏng, nút điều phối hỏng.
"""),
    ("code", """
import numpy as np
from tieuluan.ch7_agents.mas_sim import RUNNERS

rows = []
for scenario, kw in {"không lỗi": {}, "25% agent hỏng": {"crash_fraction": 0.25},
                     "nút điều phối hỏng": {"coordinator_crash": True}}.items():
    for arch, run in RUNNERS.items():
        res = [run(Config(seed=s, **kw)) for s in range(10)]
        rows.append({"kịch bản": scenario, "kiến trúc": arch,
                     "hoàn thành": np.mean([r["completion"] for r in res]),
                     "thời gian": np.mean([r["makespan"] for r in res]),
                     "thông điệp": np.mean([r["messages"] for r in res]),
                     "tải nút điều phối": np.mean([r["coordinator_load"] for r in res])})
pd.DataFrame(rows).round(2)
"""),
    ("md", """
Kết quả đầy đủ (100 seed, thêm thí nghiệm theo quy mô tới 96 agent) đã lưu sẵn; hình dưới là Hình 7.3 của báo cáo:
khi hệ lớn, coordinator tập trung thành nút cổ chai, phi tập trung tốn thông điệp gấp nhiều lần.
"""),
    ("code", """
import json
from IPython.display import Image, display
from common.paths import FIGURES, RESULTS

R = RESULTS / "tieuluan" / "ch7_agents"
mas = json.loads((R / "mas.json").read_text(encoding="utf-8"))
print(pd.DataFrame([{"số agent": s["n_agents"], "kiến trúc": a, "thời gian": s["results"][a]["makespan"]["mean"],
                     "thông điệp": s["results"][a]["messages"]["mean"]} for s in mas["scale"] for a in mas["architectures"]]).round(1))
display(Image(str(FIGURES / "tieuluan" / "ch7_agents" / "ch7_mas_scale.png"), width=900))
"""),
    ("md", """
## 3. MDP tư vấn lối sống – câu 29, 30, 36

Trạng thái = (mức HbA1c, nhóm BMI), 6 trạng thái + trạng thái kết thúc "mắc tiểu đường". Hành động: theo dõi,
tư vấn nhẹ, metformin, chương trình lối sống tích cực. Mỗi bước là một năm. Nguy cơ mắc tiểu đường và hiệu quả của
metformin/lối sống lấy từ nghiên cứu DPP (NEJM 2002); các xác suất khác là giả định minh họa.
Value iteration lặp V(s) ← max_a [R(s,a) + γ Σ P(s'|s,a) V(s')] đến khi hội tụ.
"""),
    ("code", """
from tieuluan.ch7_agents import mdp as M

mdp = M.build_mdp()
vi = M.value_iteration(mdp)
print("Số vòng lặp value iteration:", len(vi["deltas"]))
pd.DataFrame(vi["Q"], index=M.STATES, columns=M.ACTIONS_SHORT).assign(
    **{"V*": vi["V"], "π*": [M.ACTIONS_SHORT[a] for a in vi["policy"]]}).round(3)
"""),
    ("md", """
So sánh các chính sách cố định với chính sách tối ưu trên nhóm "tiền tiểu đường nặng, BMI ≥ 30" (gần với người tham
gia DPP): tỉ lệ mắc tiểu đường sau 3 năm của mô hình đặt cạnh số DPP công bố (28,9% / 21,7% / 14,4%).
"""),
    ("code", """
start = M.state_index(2, 1)
policies = {f"luôn {a}": np.full(6, i) for i, a in enumerate(M.ACTIONS_SHORT)} | {"tối ưu π*": vi["policy"]}
pd.DataFrame([{"chính sách": name, "V(s0)": M.policy_value(mdp, pol)[start],
               "mắc TĐ sau 3 năm": M.simulate_cohort(mdp, pol, start, years=3),
               "mắc TĐ sau 10 năm": M.simulate_cohort(mdp, pol, start, years=10)} for name, pol in policies.items()]).round(3)
"""),
    ("md", """
## 4. Q-learning – câu 35, 37

Agent **không biết** P và R; nó chỉ thử hành động trên bộ mô phỏng và cập nhật
Q(s,a) ← Q(s,a) + α [r + γ max Q(s',a') − Q(s,a)]. Ô dưới chạy bản nhỏ 5.000 tập (khoảng 1 giây); báo cáo dùng
50.000 tập × 5 seed.
"""),
    ("code", """
ql = M.q_learning(mdp, episodes=5000, seed=0, Q_star=vi["Q"], log_every=1000)
print(pd.DataFrame(ql["log"]).round(4))
print("Chính sách học được:", [M.ACTIONS_SHORT[a] for a in ql["policy"]])
print("Chính sách tối ưu:  ", [M.ACTIONS_SHORT[a] for a in vi["policy"]])
display(Image(str(FIGURES / "tieuluan" / "ch7_agents" / "ch7_mdp_convergence.png"), width=900))
"""),
    ("md", """
Trạng thái có thể bị chọn khác π* là nơi hai hành động gần như tương đương (chênh Q* rất nhỏ); mất mát giá trị
(`value_loss`) vì thế gần 0.

## 5. Mô hình tin cậy Nguyễn – Trần – câu 32, 38

Tin cậy kinh nghiệm E (trung bình có trọng số giảm dần của các giao dịch gần nhất), tin cậy tham chiếu R (tổng hợp
điều các agent khác chia sẻ, có trọng số theo độ đáng tin của người giới thiệu) và tin cậy tổng hợp
T = w_e·E + w_r·R. Agent điều phối mỗi ca hỏi 3 trong 8 agent tư vấn (có 2 agent nói dối và 1 agent đổi sang nói dối
ở ca 150); 3/5 phòng khám chia sẻ tin cậy báo ngược. Ô dưới chạy 10 seed cho năm phương pháp.
"""),
    ("code", """
from tieuluan.ch7_agents import trust as T

params = T.TrustParams(lying_referees=(2, 3, 4))
rows = []
for method, label in T.METHODS.items():
    acc = np.array([T.run(method, s, params)["correct"] for s in range(10)])
    rows.append({"phương pháp": label, "ca 1–30": acc[:, :30].mean(), "ca 31–150": acc[:, 30:150].mean(),
                 "ca 151–300": acc[:, 150:].mean(), "toàn bộ": acc.mean()})
pd.DataFrame(rows).round(3)
"""),
    ("code", """
display(Image(str(FIGURES / "tieuluan" / "ch7_agents" / "ch7_trust_accuracy.png"), width=900))
display(Image(str(FIGURES / "tieuluan" / "ch7_agents" / "ch7_trust_values.png"), width=900))
"""),
    ("md", """
## Tổng kết và câu hỏi thi liên quan

| Câu thi | Xem phần | Ý chính |
|---|---|---|
| 29, 30 | 3 | agent = cảm nhận → trạng thái → quyết định → hành động; MDP là mô hình quyết định của agent |
| 31, 33 | 2 | tập trung ít thông điệp nhưng nghẽn và là điểm hỏng đơn; phi tập trung chịu lỗi, tốn thông điệp; phân cấp ở giữa |
| 32, 34 | 1, 5 | vai trò, giao tiếp FIPA-ACL, Contract Net; tin cậy khi hợp tác với agent có thể nói dối |
| 35, 37 | 4 | Q-learning học chính sách từ tương tác, không cần biết P và R |
| 36 | 3 | MDP = (S, A, P, R, γ), phương trình Bellman, value iteration |
| 38 | 2, 5 | phối hợp, chịu lỗi, bảo mật (agent nói dối), đánh giá nhiều seed và nhiều kịch bản |
"""),
]


if __name__ == "__main__":
    print(build_notebook(CELLS, OUT))
