"""Tab Chương 7: chính sách tối ưu của MDP, ba kiến trúc hệ đa agent khi có agent hỏng, mô hình tin cậy khi có agent nói dối."""

from __future__ import annotations

import dataclasses

import numpy as np

from tieuluan.ch7_agents import mas_sim as S
from tieuluan.ch7_agents import mdp as M
from tieuluan.ch7_agents import trust as T
from tieuluan.ch7_agents.acl import MessageLog

RUNS = 20                                      # số lượt mô phỏng lấy trung bình
METHODS = {"random": "Không dùng tin cậy", "exp_decay": "Chỉ kinh nghiệm của mình", "combo_naive": "Thêm lời giới thiệu, tin tất cả",
           "combo_full": "Thêm lời giới thiệu, có kiểm tra người nói"}


def bounded(body: dict, key: str, low, high, default):
    value = type(low)(body.get(key, default))
    if not low <= value <= high:
        raise ValueError(f"{key} phải trong khoảng {low}–{high}")
    return value


def mdp(body: dict) -> dict:
    gamma, burden = bounded(body, "gamma", 0.5, 0.99, 0.95), bounded(body, "burden", 0.0, 5.0, 1.0)
    env = M.build_mdp(gamma, M.ACTION_COST * burden)
    best = M.value_iteration(env)
    learned = M.q_learning(env, episodes=4000, seed=bounded(body, "seed", 0, 10 ** 6, 0))
    watch = np.zeros(env.n_states, dtype=int)
    return {"glycemia": M.GLYCEMIA, "weight": M.WEIGHT, "actions": M.ACTIONS,
            "policy": best["policy"].tolist(), "Q": best["Q"].tolist(), "iterations": len(best["deltas"]),
            "learned": learned["policy"].tolist(), "episodes": 4000,
            "ten_year": [{"watch": M.simulate_cohort(env, watch, s, n=8000), "best": M.simulate_cohort(env, best["policy"], s, n=8000)}
                         for s in range(env.n_states)]}


def mas(body: dict) -> dict:
    cfg = S.Config(n_per_type=bounded(body, "workers", 2, 10, 4), n_patients=bounded(body, "patients", 10, 200, 60),
                   crash_fraction=bounded(body, "crash", 0.0, 0.6, 0.0), coordinator_crash=bool(body.get("coordinator_crash")))
    seed, out = bounded(body, "seed", 0, 10 ** 6, 0), []
    for name, run in S.RUNNERS.items():
        rows = [run(dataclasses.replace(cfg, seed=seed + k)) for k in range(RUNS)]
        spans = [r["makespan"] for r in rows if np.isfinite(r["makespan"])]
        out.append({"name": name, "completion": float(np.mean([r["completion"] for r in rows])),
                    "makespan": float(np.mean(spans)) if spans else None,
                    "messages": float(np.mean([r["messages"] for r in rows])), "peak": float(np.mean([r["peak_node_load"] for r in rows]))})
    log = MessageLog(keep=True)                # vết một vòng đấu thầu Contract Net cho bệnh nhân đầu tiên
    S.run_decentralized(dataclasses.replace(cfg, n_patients=1, crash_fraction=0.0, coordinator_crash=False, seed=seed), log)
    first = log.messages[0].conversation_id
    trace = [{"time": m.time, "act": m.performative, "from": m.sender, "to": m.receiver, "content": m.content}
             for m in log.messages if m.conversation_id == first]
    return {"runs": RUNS, "architectures": out, "trace": sorted(trace, key=lambda m: m["time"])}


def replay(body: dict) -> dict:
    """Một lượt chạy của ba kiến trúc với cùng bộ agent và lịch hỏng, ghi lại mọi thông điệp để dựng hoạt cảnh."""
    cfg = S.Config(n_per_type=bounded(body, "workers", 2, 6, 4), n_patients=bounded(body, "patients", 10, 60, 30),
                   crash_fraction=bounded(body, "crash", 0.0, 0.6, 0.25), coordinator_crash=bool(body.get("coordinator_crash")),
                   seed=bounded(body, "seed", 0, 10 ** 6, 0))
    workers, boss_crash = S.make_workers(cfg)
    lanes = []
    for name, run in S.RUNNERS.items():
        log = MessageLog(keep=True)
        summary = run(cfg, log)
        done = {}
        for m in log.messages:                 # ca xong: có tin báo cho bệnh nhân, hoặc (phi tập trung) bước 3 hoàn thành
            if m.performative == "inform" and m.receiver.startswith("patient-"):
                done[int(m.receiver.split("-")[1])] = m.time
            elif m.performative == "inform-done" and m.conversation_id.endswith("-step-3"):
                done[int(m.receiver.split("-")[1])] = m.time
        lanes.append({"name": name, "completion": summary["completion"], "messages": [[round(m.time, 3), m.performative, m.sender, m.receiver]
                      for m in sorted(log.messages, key=lambda m: m.time)], "done": sorted([t, p] for p, t in done.items())})
    return {"workers": [{"name": w.name, "crash": w.crash_at} for w in workers], "boss_crash": boss_crash,
            "patients": cfg.n_patients, "lanes": lanes}


def trust(body: dict) -> dict:
    liars, seed = bounded(body, "liars", 0, 5, 3), bounded(body, "seed", 0, 10 ** 6, 0)
    params = T.TrustParams(lying_referees=tuple(range(T.N_REFEREES - liars, T.N_REFEREES)))
    rows, show = [], None
    for method, label in METHODS.items():
        runs = [T.run(method, seed + k, params) for k in range(5)]
        rows.append({"label": label, "accuracy": float(np.mean([r["correct"].mean() for r in runs]))})
        if method == "combo_full":
            show = runs[0]
    return {"methods": rows, "advisors": T.ADVISORS, "true_accuracy": T.ACCURACY.tolist(), "switch": T.SWITCH_ROUND,
            "trust": show["trust"][::3].T.tolist(), "step": 3, "credibility": show["credibility"][-1].tolist(),
            "lying": [i >= T.N_REFEREES - liars for i in range(T.N_REFEREES)]}


ROUTES = {"mdp": mdp, "mas": mas, "replay": replay, "trust": trust}
