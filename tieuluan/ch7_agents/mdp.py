"""MDP "agent tư vấn lối sống cho người tiền tiểu đường": định nghĩa, value iteration và Q-learning.

Nói đơn giản: mỗi năm agent nhìn trạng thái của một người (mức đường huyết theo HbA1c và có béo phì hay không),
chọn một can thiệp (theo dõi, tư vấn nhẹ, metformin, chương trình lối sống tích cực), rồi người đó chuyển sang trạng
thái năm sau theo xác suất. Mục tiêu: tối đa hóa tổng "chất lượng sống" có chiết khấu, trừ đi gánh nặng can thiệp.

Nguồn xác suất:
  - tỉ lệ mới mắc tiểu đường ở nhóm tiền tiểu đường nặng, béo phì, không can thiệp = 11,0/100 người-năm; metformin 7,8;
    lối sống tích cực 4,8 (Diabetes Prevention Program, NEJM 2002) -> nguy cơ tương đối RR = 0,709 và 0,436;
  - tiền tiểu đường nói chung tiến triển khoảng 5–10%/năm (Tabák và cộng sự, Lancet 2012) -> mức nhẹ lấy 5%;
  - các xác suất cải thiện/xấu đi giữa các mức, giảm cân, hệ số béo phì, điểm tiện ích là GIẢ ĐỊNH minh họa.
"""

from __future__ import annotations

import bisect
import random
from dataclasses import dataclass

import numpy as np

GLYCEMIA = ["Bình thường (A1C < 5,7%)", "Tiền TĐ nhẹ (5,7–5,9%)", "Tiền TĐ nặng (6,0–6,4%)"]
WEIGHT = ["BMI < 30", "BMI ≥ 30"]
ACTIONS = ["Theo dõi định kỳ", "Tư vấn lối sống nhẹ", "Metformin", "Chương trình lối sống tích cực"]
ACTIONS_SHORT = ["theo dõi", "tư vấn nhẹ", "metformin", "lối sống tích cực"]
STATES = [f"{g}, {w}" for g in GLYCEMIA for w in WEIGHT]   # 6 trạng thái sống; tiểu đường là trạng thái kết thúc

# --- tham số (năm làm một bước) ---------------------------------------------------------------------------------
BASE_INCIDENCE = np.array([0.01, 0.05, 0.11])     # P(mắc TĐ/năm) theo mức đường huyết, ở người béo phì, không can thiệp
OBESITY_FACTOR = np.array([0.6, 1.0])             # người BMI < 30 có nguy cơ bằng 60% người béo phì (giả định)
RELATIVE_RISK = np.array([1.0, 0.85, 7.8 / 11.0, 4.8 / 11.0])   # DPP: metformin 7,8 và lối sống 4,8 so với 11,0
IMPROVE = np.array([0.10, 0.15, 0.18, 0.25])      # P(lên một mức tốt hơn) theo hành động (giả định)
WORSEN = np.array([0.15, 0.12, 0.10, 0.08])       # P(xuống một mức) nếu chưa mắc TĐ (giả định)
LOSE_OBESITY = np.array([0.03, 0.08, 0.06, 0.20])  # P(BMI từ ≥ 30 xuống < 30) (giả định; DPP giảm ~7% cân nặng)
GAIN_OBESITY = np.array([0.06, 0.04, 0.04, 0.02])  # P(BMI từ < 30 lên ≥ 30) (giả định)
UTILITY = np.array([1.00, 0.98, 0.96])            # điểm tiện ích một năm theo mức đường huyết (giả định)
OBESITY_PENALTY = 0.02
ACTION_COST = np.array([0.0, 0.01, 0.02, 0.05])   # gánh nặng/chi phí can thiệp quy về đơn vị tiện ích (giả định)
DIABETES_UTILITY = 0.80                             # tiện ích mỗi năm sau khi mắc tiểu đường
GAMMA = 0.95


@dataclass
class MDP:
    """Bộ năm (S, A, P, R, γ). P[s, a, s'] với s' = 6 là trạng thái kết thúc 'mắc tiểu đường'."""
    P: np.ndarray            # (6, 4, 7)
    R: np.ndarray            # (6, 4) phần thưởng kỳ vọng khi ở s và chọn a
    gamma: float
    terminal_value: float    # giá trị của trạng thái kết thúc = tiện ích TĐ / (1 − γ)

    @property
    def n_states(self) -> int:
        return self.R.shape[0]

    @property
    def n_actions(self) -> int:
        return self.R.shape[1]


def state_index(g: int, w: int) -> int:
    return 2 * g + w


def build_mdp(gamma: float = GAMMA, action_cost: np.ndarray = ACTION_COST) -> MDP:
    """Dựng ma trận chuyển P và phần thưởng R từ các tham số ở trên (action_cost đổi được để phân tích độ nhạy)."""
    P = np.zeros((6, 4, 7))
    R = np.zeros((6, 4))
    for g in range(3):
        for w in range(2):
            s = state_index(g, w)
            for a in range(4):
                p_diabetes = BASE_INCIDENCE[g] * OBESITY_FACTOR[w] * RELATIVE_RISK[a]
                up = IMPROVE[a] if g > 0 else 0.0
                down = WORSEN[a] if g < 2 else 0.0
                glyc = {g - 1: up, g + 1: down, g: 1 - up - down}
                lose = LOSE_OBESITY[a] if w == 1 else 0.0
                gain = GAIN_OBESITY[a] if w == 0 else 0.0
                wt = {0: lose if w == 1 else 1 - gain, 1: gain if w == 0 else 1 - lose}
                for g2, pg in glyc.items():
                    for w2, pw in wt.items():
                        if pg > 0 and pw > 0:
                            P[s, a, state_index(g2, w2)] += (1 - p_diabetes) * pg * pw
                P[s, a, 6] = p_diabetes
                R[s, a] = UTILITY[g] - OBESITY_PENALTY * w - action_cost[a]
    assert np.allclose(P.sum(axis=2), 1.0)
    return MDP(P, R, gamma, DIABETES_UTILITY / (1 - gamma))


def q_from_v(mdp: MDP, V: np.ndarray) -> np.ndarray:
    """Q(s,a) = R(s,a) + γ Σ_s' P(s'|s,a) V(s'), với V(kết thúc) = giá trị cố định."""
    V_full = np.append(V, mdp.terminal_value)
    return mdp.R + mdp.gamma * mdp.P @ V_full


def value_iteration(mdp: MDP, tol: float = 1e-8, max_iter: int = 2000) -> dict:
    """Lặp phương trình tối ưu Bellman V_{k+1}(s) = max_a Q_k(s,a) tới khi thay đổi lớn nhất < tol.

    Trả về V∗, Q∗, chính sách tham lam π∗ và lịch sử ‖V_{k+1} − V_k‖∞ để vẽ đường hội tụ.
    """
    V = np.zeros(mdp.n_states)
    deltas = []
    for _ in range(max_iter):
        V_new = q_from_v(mdp, V).max(axis=1)
        deltas.append(float(np.abs(V_new - V).max()))
        V = V_new
        if deltas[-1] < tol:
            break
    Q = q_from_v(mdp, V)
    return {"V": V, "Q": Q, "policy": Q.argmax(axis=1), "deltas": deltas}


def policy_value(mdp: MDP, policy: np.ndarray) -> np.ndarray:
    """Đánh giá chính sách cố định bằng cách giải hệ tuyến tính V = R_π + γ P_π V (chính xác, không lặp)."""
    idx = np.arange(mdp.n_states)
    P_pi, R_pi = mdp.P[idx, policy], mdp.R[idx, policy]
    A = np.eye(mdp.n_states) - mdp.gamma * P_pi[:, :6]
    b = R_pi + mdp.gamma * P_pi[:, 6] * mdp.terminal_value
    return np.linalg.solve(A, b)


def q_learning(mdp: MDP, episodes: int = 20000, horizon: int = 60, seed: int = 0, epsilon: float = 0.2,
               Q_star: np.ndarray | None = None, log_every: int = 250) -> dict:
    """Q-learning dạng bảng: agent KHÔNG biết P và R, chỉ thử hành động và quan sát (s, a, r, s').

    Cập nhật: Q(s,a) ← Q(s,a) + α [r + γ max_a' Q(s',a') − Q(s,a)], α = 1/(1 + n(s,a))^0.7 giảm dần theo số lần thăm.
    Mỗi tập (episode) bắt đầu ở một trạng thái ngẫu nhiên, kết thúc khi mắc tiểu đường hoặc sau `horizon` năm.
    Ghi lại theo số tập: sai số max|Q − Q∗|, tỉ lệ trạng thái mà chính sách học được trùng π∗, và mất mát giá trị
    max_s [V∗(s) − V^π(s)] khi dùng chính sách đang học (bằng 0 nghĩa là tốt ngang chính sách tối ưu).
    """
    rng = random.Random(seed)
    n_s, n_a = mdp.n_states, mdp.n_actions
    cum = mdp.P.cumsum(axis=2).tolist()          # phân phối tích lũy để rút s' nhanh bằng bisect
    R, gamma, v_end = mdp.R.tolist(), mdp.gamma, mdp.terminal_value
    Q = [[0.0] * n_a for _ in range(n_s)]
    visits = [[0] * n_a for _ in range(n_s)]
    log = []
    for ep in range(1, episodes + 1):
        s = rng.randrange(n_s)
        for _ in range(horizon):
            a = rng.randrange(n_a) if rng.random() < epsilon else max(range(n_a), key=Q[s].__getitem__)
            s2 = min(bisect.bisect_right(cum[s][a], rng.random()), 6)
            target = R[s][a] + gamma * (v_end if s2 == 6 else max(Q[s2]))
            visits[s][a] += 1
            Q[s][a] += (target - Q[s][a]) / (1 + visits[s][a]) ** 0.7
            if s2 == 6:
                break
            s = s2
        if Q_star is not None and ep % log_every == 0:
            q = np.array(Q)
            loss = Q_star.max(axis=1) - policy_value(mdp, q.argmax(axis=1))   # mất mát giá trị nếu dùng chính sách đang học
            log.append({"episode": ep, "max_abs_error": float(np.abs(q - Q_star).max()),
                        "policy_match": float((q.argmax(axis=1) == Q_star.argmax(axis=1)).mean()),
                        "value_loss": float(loss.max())})
    Q = np.array(Q)
    return {"Q": Q, "policy": Q.argmax(axis=1), "log": log, "visits": np.array(visits)}


def simulate_cohort(mdp: MDP, policy: np.ndarray, start: int, years: int = 10, n: int = 20000,
                    seed: int = 0) -> float:
    """Tỉ lệ người mắc tiểu đường sau `years` năm khi cả nhóm cùng bắt đầu ở `start` và theo `policy`."""
    rng = np.random.default_rng(seed)
    state = np.full(n, start)
    for _ in range(years):
        alive = state < 6
        cum = mdp.P[state[alive], policy[state[alive]]].cumsum(axis=1)
        state[alive] = np.minimum((rng.random((alive.sum(), 1)) > cum).sum(axis=1), 6)
    return float((state == 6).mean())
