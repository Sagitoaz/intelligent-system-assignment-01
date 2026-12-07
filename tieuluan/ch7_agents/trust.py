"""Mô hình tin cậy kết hợp của Nguyễn Mạnh Hùng và Trần Đình Quế, cài đặt và mô phỏng với agent "nói dối".

Ba thành phần (Nguyen & Tran, IJICIC 2013; ICCCI 2012; VJCS 2015):
  - tin cậy kinh nghiệm E_ij: trung bình có trọng số của độ tin cậy các giao dịch gần nhất giữa i và j, trọng số giảm
    dần từ giao dịch mới nhất về cũ (công thức (1)–(2) trong bài VJCS 2015);
  - tin cậy tham chiếu (uy tín) R_ij: tổng hợp tin cậy kinh nghiệm mà các agent khác l chia sẻ về j (công thức (3));
    bài ICCCI 2012 bổ sung cơ chế để i đánh giá độ đáng tin của chính người giới thiệu l, vì l có thể nói dối;
  - tin cậy tổng hợp T_ij = w_e·E_ij + w_r·R_ij với w_e + w_r = 1 (công thức (7), bỏ thành phần tương tự hồ sơ).

Kịch bản: agent điều phối (giống "bác sĩ trưởng" của Project 01) mỗi ca chỉ hỏi được 3 trong 8 agent tư vấn về việc bệnh
nhân có nguy cơ cao hay không. Agent tư vấn có độ chính xác khác nhau; hai agent thường xuyên trả lời sai (nói dối),
một agent "chiến lược" nói thật 150 ca đầu rồi đổi sang nói dối. Năm phòng khám khác chia sẻ tin cậy của họ, trong đó
ba phòng khám báo ngược sự thật. Sau mỗi ca, kết quả xét nghiệm cho biết ai đúng ai sai (độ tin cậy giao dịch 1 hoặc 0).

Phần do chương tự chọn (bài báo để ngỏ cho người thiết kế): trọng số giao dịch w_k ∝ ρ^(k−1) trên 20 giao dịch gần
nhất; w_e = n/(n + κ) tăng theo số giao dịch n; độ đáng tin người giới thiệu c_l = max(0, 1 − 2·trung bình |r_l − E|).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

ADVISORS = ["A1", "A2", "A3", "A4", "A5", "L1", "L2", "S1"]
ACCURACY = np.array([0.85, 0.80, 0.75, 0.70, 0.65, 0.25, 0.30, 0.90])   # S1: 0,90 trước khi đổi, 0,10 sau khi đổi
STRATEGIC, SWITCH_ROUND, STRATEGIC_AFTER = 7, 150, 0.10
N_REFEREES = 5
METHODS = {
    "random": "Chọn ngẫu nhiên, bỏ phiếu đa số (không dùng tin cậy)",
    "exp_flat": "Chỉ tin cậy kinh nghiệm, trung bình đều",
    "exp_decay": "Chỉ tin cậy kinh nghiệm, trọng số giảm dần (7.9)",
    "combo_naive": "Kết hợp kinh nghiệm + tham chiếu, tin mọi người giới thiệu",
    "combo_full": "Kết hợp kinh nghiệm + tham chiếu có đánh giá người giới thiệu",
}


@dataclass
class TrustParams:
    rounds: int = 300
    consult: int = 3            # số agent tư vấn được hỏi mỗi ca
    epsilon: float = 0.1        # xác suất chọn ngẫu nhiên để tiếp tục khám phá
    window: int = 20            # số giao dịch gần nhất dùng cho E
    rho: float = 0.9            # hệ số giảm trọng số theo độ cũ của giao dịch
    kappa: float = 5.0          # w_e = n / (n + κ)
    prevalence: float = 0.35
    referee_history: int = 30   # số ca các phòng khám khác đã có trước khi mô phỏng bắt đầu
    lying_referees: tuple = (2, 3, 4)   # chỉ số các phòng khám báo ngược tin cậy (1 − E); () = mọi người trung thực


def accuracy_at(t: int) -> np.ndarray:
    acc = ACCURACY.copy()
    if t >= SWITCH_ROUND:
        acc[STRATEGIC] = STRATEGIC_AFTER
    return acc


def transaction_weights(n: int, rho: float) -> np.ndarray:
    """Trọng số w_1 ≥ w_2 ≥ ... ≥ w_n, tổng bằng 1 (w_1 cho giao dịch mới nhất) – điều kiện (2) của mô hình."""
    w = rho ** np.arange(n)
    return w / w.sum()


def experience_trust(history: list[int], params: TrustParams, decay: bool = True) -> float | None:
    """E_ij = Σ_k t^k_ij · w_k trên các giao dịch gần nhất; None nếu chưa từng giao dịch."""
    if not history:
        return None
    if not decay:
        return float(np.mean(history))
    recent = np.array(history[-params.window:][::-1], dtype=float)      # phần tử đầu = giao dịch mới nhất
    return float(recent @ transaction_weights(len(recent), params.rho))


def reference_trust(reports: np.ndarray, credibility: np.ndarray | None = None) -> float:
    """R_ij: trung bình (có trọng số độ đáng tin của người giới thiệu nếu có) các tin cậy được chia sẻ."""
    if credibility is None or credibility.sum() == 0:
        return float(reports.mean())
    return float(reports @ credibility / credibility.sum())


def referee_credibility(reports: np.ndarray, own: list[float | None], min_n: list[int], n_min: int = 3) -> np.ndarray:
    """Độ đáng tin của từng người giới thiệu: so điều họ báo với kinh nghiệm của chính mình trên các agent đã quen.

    reports: (số người giới thiệu, số agent tư vấn). Chưa có agent nào đủ quen thì tin tất cả như nhau (= 1).
    """
    known = [j for j, (e, n) in enumerate(zip(own, min_n)) if e is not None and n >= n_min]
    if not known:
        return np.ones(reports.shape[0])
    gap = np.abs(reports[:, known] - np.array([own[j] for j in known])).mean(axis=1)
    return np.clip(1 - 2 * gap, 0, 1)


def combined_trust(E: float | None, n: int, R: float | None, kappa: float) -> float:
    """T_ij = w_e·E + w_r·R với w_e = n/(n+κ); thiếu thành phần nào thì dùng thành phần còn lại, thiếu cả hai thì 0,5."""
    if E is None and R is None:
        return 0.5
    if R is None:
        return E
    if E is None:
        return R
    w_e = n / (n + kappa)
    return w_e * E + (1 - w_e) * R


def draw_world(seed: int, params: TrustParams) -> dict:
    """Rút trước mọi yếu tố ngẫu nhiên (nhãn thật, câu trả lời của agent, lịch sử phòng khám khác, khám phá) để năm
    phương pháp được so trên CÙNG một chuỗi ca bệnh."""
    rng = np.random.default_rng(seed)
    T, J = params.rounds, len(ADVISORS)
    acc = np.array([accuracy_at(t) for t in range(T)])
    truth = (rng.random(T) < params.prevalence).astype(int)
    correct = rng.random((T, J)) < acc
    referee_correct = rng.random((params.referee_history + T, N_REFEREES, J)) < np.vstack(
        [np.tile(ACCURACY, (params.referee_history, 1)), acc])[:, None, :]
    return {"truth": truth, "correct": correct, "referee_correct": referee_correct,
            "explore": rng.random(T), "random_pick": rng.random((T, J)), "tie": rng.random((T, J)) * 1e-6}


def referee_reports(world: dict, t: int, params: TrustParams) -> np.ndarray:
    """Tin cậy kinh nghiệm mà 5 phòng khám chia sẻ lúc ca t; phòng khám nói dối báo 1 − E."""
    hist = world["referee_correct"][: params.referee_history + t].astype(float)      # (thời gian, người, agent)
    recent = hist[-params.window:][::-1]
    E = np.einsum("t,tlj->lj", transaction_weights(len(recent), params.rho), recent)
    liars = list(params.lying_referees)
    E[liars] = 1 - E[liars]
    return E


def run(method: str, seed: int, params: TrustParams = TrustParams()) -> dict:
    """Chạy một phương pháp trên một thế giới; trả về đúng/sai mỗi ca, tin cậy T_ij theo thời gian của 8 agent tư vấn
    và (với combo_full) độ đáng tin của 5 người giới thiệu."""
    world = draw_world(seed, params)
    J = len(ADVISORS)
    history: list[list[int]] = [[] for _ in range(J)]
    decided, trust_log, cred_log = [], [], []
    for t in range(params.rounds):
        decay = method != "exp_flat"
        E = [experience_trust(h, params, decay) for h in history]
        n = [len(h) for h in history]
        if method.startswith("combo"):
            reports = referee_reports(world, t, params)
            cred = referee_credibility(reports, E, n) if method == "combo_full" else None
            cred_log.append(None if cred is None else cred.tolist())
            trust = np.array([combined_trust(E[j], n[j], reference_trust(reports[:, j], cred), params.kappa) for j in range(J)])
        else:
            trust = np.array([0.5 if e is None else e for e in E])
        if method == "random" or world["explore"][t] < params.epsilon:
            chosen = np.argsort(world["random_pick"][t])[: params.consult]
        else:
            chosen = np.argsort(-(trust + world["tie"][t]))[: params.consult]
        y = world["truth"][t]
        votes = np.where(world["correct"][t, chosen], y, 1 - y)
        weights = np.ones(len(chosen)) if method == "random" else np.clip(trust[chosen] - 0.5, 0, None)
        score = (weights * (2 * votes - 1)).sum()
        if score == 0:                                   # không ai đủ tin cậy: quay về bỏ phiếu đa số
            score = (2 * votes - 1).sum()
        decided.append(int((score > 0) == bool(y)))
        for j in chosen:                                 # kết quả xét nghiệm về: cập nhật độ tin cậy giao dịch
            history[j].append(int(world["correct"][t, j]))
        trust_log.append(trust.tolist())
    return {"correct": np.array(decided), "trust": np.array(trust_log),
            "credibility": np.array(cred_log) if cred_log and cred_log[0] is not None else None}
