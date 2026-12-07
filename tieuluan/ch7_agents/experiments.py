"""Chạy toàn bộ thực nghiệm Chương 7 và ghi kết quả JSON vào results/tieuluan/ch7_agents/.

Chạy:  python -m tieuluan.ch7_agents.experiments      (khoảng 2–3 phút trên CPU, chỉ dùng NumPy)

  1. mdp.json    : MDP tư vấn lối sống, value iteration, Q-learning (5 seed), so sánh chính sách, độ nhạy chi phí
  2. mas.json    : ba kiến trúc MAS theo quy mô và theo tỉ lệ agent hỏng, kịch bản nút điều phối hỏng
  3. trust.json  : mô hình tin cậy Nguyễn–Trần, 5 phương pháp × 2 kịch bản người giới thiệu
  4. acl_trace.json : vết hội thoại Contract Net bằng thông điệp FIPA-ACL
"""

from __future__ import annotations

import json
import time
from collections import Counter

import numpy as np

from common.paths import RESULTS
from tieuluan.ch7_agents import mdp as M
from tieuluan.ch7_agents import trust as T
from tieuluan.ch7_agents.acl import MessageLog
from tieuluan.ch7_agents.mas_sim import ARCHITECTURES, RUNNERS, Config, run_decentralized

OUT = RESULTS / "tieuluan" / "ch7_agents"
START = M.state_index(2, 1)            # người tiền tiểu đường nặng, béo phì: gần với nhóm tham gia DPP


def save(name: str, obj: dict) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{name}.json").write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")


# ------------------------------------------------------------------------------------------------ 1. MDP và RL
def fixed_policies(vi: dict, ql_policy: np.ndarray) -> dict:
    policies = {f"Luôn {name}": np.full(6, a) for a, name in enumerate(M.ACTIONS_SHORT)}
    policies["Tối ưu π∗ (value iteration)"] = vi["policy"]
    policies["Học bằng Q-learning (seed 0)"] = ql_policy
    return policies


def experiment_mdp(episodes: int = 50000, seeds: int = 5) -> dict:
    mdp = M.build_mdp()
    vi = M.value_iteration(mdp)
    runs = [M.q_learning(mdp, episodes=episodes, seed=s, Q_star=vi["Q"], log_every=500) for s in range(seeds)]
    comparison = []
    for name, pol in fixed_policies(vi, runs[0]["policy"]).items():
        V = M.policy_value(mdp, pol)
        comparison.append({"policy": name, "value_start": float(V[START]), "value_mean": float(V.mean()),
                           "incidence_3y": M.simulate_cohort(mdp, pol, START, years=3),
                           "incidence_10y": M.simulate_cohort(mdp, pol, START, years=10)})
    sensitivity = []
    for cost in (0.02, 0.05, 0.08, 0.12):
        costs = M.ACTION_COST.copy()
        costs[3] = cost
        sensitivity.append({"intensive_cost": cost,
                            "policy": [M.ACTIONS_SHORT[a] for a in M.value_iteration(M.build_mdp(action_cost=costs))["policy"]]})
    return {
        "states": M.STATES, "actions": M.ACTIONS, "gamma": mdp.gamma, "terminal_value": mdp.terminal_value,
        "P": mdp.P.round(5).tolist(), "R": mdp.R.round(5).tolist(),
        "V": vi["V"].tolist(), "Q": vi["Q"].tolist(), "policy": [M.ACTIONS[a] for a in vi["policy"]],
        "vi_iterations": len(vi["deltas"]), "vi_deltas": vi["deltas"],
        "q_learning": {"episodes": episodes, "seeds": seeds, "epsilon": 0.2,
                       "logs": [r["log"] for r in runs],
                       "final_Q_seed0": runs[0]["Q"].tolist(),
                       "policies": [[M.ACTIONS[a] for a in r["policy"]] for r in runs],
                       "visits_seed0": runs[0]["visits"].tolist()},
        "comparison": comparison, "sensitivity": sensitivity,
        "dpp_reference": {"incidence_3y": {"Luôn theo dõi": 0.289, "Luôn metformin": 0.217, "Luôn lối sống tích cực": 0.144}},
    }


# ------------------------------------------------------------------------------------------------ 2. Ba kiến trúc MAS
def average_runs(cfgs: list[Config]) -> dict:
    out = {}
    for arch, runner in RUNNERS.items():
        res = [runner(c) for c in cfgs]
        out[arch] = {k: {"mean": float(np.nanmean([r[k] for r in res])), "std": float(np.nanstd([r[k] for r in res]))}
                     for k in res[0]}
    return out


def experiment_mas(seeds: int = 100) -> dict:
    scale = []
    for k in (4, 8, 16, 32):
        cfgs = [Config(n_per_type=k, n_patients=30 * k, seed=s) for s in range(seeds // 2)]
        scale.append({"n_per_type": k, "n_agents": 3 * k, "n_patients": 30 * k, "results": average_runs(cfgs)})
    failures = []
    for f in (0.0, 0.25, 0.5, 0.75):
        failures.append({"crash_fraction": f, "results": average_runs([Config(crash_fraction=f, seed=s) for s in range(seeds)])})
    coordinator = average_runs([Config(coordinator_crash=True, seed=s) for s in range(seeds)])
    return {"architectures": list(ARCHITECTURES), "config": Config().__dict__, "scale": scale, "failures": failures,
            "coordinator_crash": coordinator, "seeds": seeds}


# ------------------------------------------------------------------------------------------------ 3. Mô hình tin cậy
PHASES = {"Ca 1–30 (khởi đầu lạnh)": (0, 30), "Ca 31–150": (30, 150), "Ca 151–300 (S1 đổi sang nói dối)": (150, 300),
          "Toàn bộ 300 ca": (0, 300)}


def experiment_trust(seeds: int = 150) -> dict:
    scenarios = {"Người giới thiệu trung thực": (), "3/5 người giới thiệu nói dối": (2, 3, 4)}
    out = {}
    for scen, liars in scenarios.items():
        params = T.TrustParams(lying_referees=liars)
        res = {}
        for method in T.METHODS:
            runs = [T.run(method, s, params) for s in range(seeds)]
            correct = np.array([r["correct"] for r in runs], dtype=float)
            entry = {"curve": correct.mean(axis=0).tolist(),
                     "phases": {p: float(correct[:, a:b].mean()) for p, (a, b) in PHASES.items()},
                     "phase_std": {p: float(correct[:, a:b].mean(axis=1).std()) for p, (a, b) in PHASES.items()}}
            if method == "combo_full":
                entry["trust_mean"] = np.mean([r["trust"] for r in runs], axis=0).tolist()
                entry["credibility_mean"] = np.mean([r["credibility"] for r in runs], axis=0).tolist()
            res[method] = entry
        out[scen] = res
    return {"advisors": T.ADVISORS, "accuracy": T.ACCURACY.tolist(), "switch_round": T.SWITCH_ROUND,
            "methods": T.METHODS, "params": T.TrustParams().__dict__, "seeds": seeds, "scenarios": out}


# ------------------------------------------------------------------------------------------------ 4. Vết FIPA-ACL
def experiment_trace() -> dict:
    """Hai bệnh nhân, mỗi loại 3 agent; một agent dự đoán hỏng sau khi thắng thầu (seed 5 được chọn vì có nhánh
    hỏng – đấu thầu lại, để vết minh họa đủ cả đường thành công lẫn đường lỗi). Ghi lại mọi thông điệp."""
    log = MessageLog(keep=True)
    cfg = Config(n_per_type=3, n_patients=2, crash_fraction=0.12, seed=5)
    summary = run_decentralized(cfg, log)
    rows = [m.as_row() for m in log.messages]
    return {"summary": summary, "n_messages": len(rows),
            "by_performative": dict(Counter(r["performative"] for r in rows)), "messages": rows}


def main() -> None:
    for name, fn in (("mdp", experiment_mdp), ("mas", experiment_mas), ("trust", experiment_trust),
                     ("acl_trace", experiment_trace)):
        t0 = time.time()
        save(name, fn())
        print(f"{name}: {time.time() - t0:.1f} s")


if __name__ == "__main__":
    main()
