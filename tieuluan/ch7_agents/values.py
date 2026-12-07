"""Số liệu và bảng của Chương 7 cho báo cáo: values() -> (giá trị {{v:ch7.*}}, bảng {{t:ch7.*}}).

Mọi con số đọc từ results/tieuluan/ch7_agents/*.json (do experiments.py tạo) hoặc từ tham số khai báo trong mdp.py,
nên chạy lại thực nghiệm thì chương tự cập nhật.
"""

from __future__ import annotations

import json

import numpy as np

from tieuluan.ch7_agents import mdp as M
from tieuluan.ch7_agents import trust as T
from tieuluan.ch7_agents.experiments import OUT, PHASES
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

ARCHS = ["Tập trung", "Phi tập trung (Contract Net)", "Phân cấp"]
SHORT = {"Tập trung": "Tập trung", "Phi tập trung (Contract Net)": "Phi tập trung", "Phân cấp": "Phân cấp"}


def load(name: str) -> dict:
    return json.loads((OUT / f"{name}.json").read_text(encoding="utf-8"))


def state_name(s: str) -> str:
    """Tên trạng thái dùng được trong ô bảng Markdown (thay dấu | bằng dấu phẩy)."""
    return s.replace(" | ", ", ")


# ------------------------------------------------------------------------------------------------ MDP
def mdp_values(v: dict, t: dict) -> None:
    d = load("mdp")
    Q, V = np.array(d["Q"]), np.array(d["V"])
    v["ch7.mdp.gamma"] = vn(d["gamma"], 2)
    v["ch7.mdp.vterm"] = vn(d["terminal_value"], 1)
    v["ch7.mdp.vi_iter"] = vn_int(d["vi_iterations"])
    v["ch7.mdp.n_states"] = len(d["states"])
    t["ch7.mdp_params"] = md_table(
        ["Hành động", "Nguy cơ tương đối mắc TĐ", "P(lên 1 mức tốt hơn)", "P(xuống 1 mức)", "P(BMI ≥ 30 → < 30)",
         "P(BMI < 30 → ≥ 30)", "Chi phí/gánh nặng"],
        [[M.ACTIONS[a], vn(M.RELATIVE_RISK[a], 3), vn(M.IMPROVE[a], 2), vn(M.WORSEN[a], 2), vn(M.LOSE_OBESITY[a], 2),
          vn(M.GAIN_OBESITY[a], 2), vn(M.ACTION_COST[a], 3)] for a in range(4)])
    v["ch7.mdp.base_inc"] = ", ".join(vn_pct(x, 0) for x in M.BASE_INCIDENCE)
    v["ch7.mdp.rr_met"], v["ch7.mdp.rr_life"] = vn(M.RELATIVE_RISK[2], 3), vn(M.RELATIVE_RISK[3], 3)

    ql = d["q_learning"]
    q0 = np.array(ql["final_Q_seed0"])
    gaps = np.sort(Q, axis=1)[:, -1] - np.sort(Q, axis=1)[:, -2]
    t["ch7.mdp_policy"] = md_table(
        ["Trạng thái (mức đường huyết, BMI)", "V∗(s)"] + [f"Q∗(s, {a})" for a in M.ACTIONS_SHORT]
        + ["π∗(s)", "Chênh lệch Q tốt nhất – nhì", "Q-learning (seed 0) chọn"],
        [[state_name(d["states"][s]), vn(V[s], 3)] + [vn(q, 3) for q in Q[s]]
         + [M.ACTIONS_SHORT[int(Q[s].argmax())], vn(gaps[s], 4), M.ACTIONS_SHORT[int(q0[s].argmax())]]
         for s in range(len(V))])
    hard = int(gaps.argmin())
    v["ch7.mdp.hard_state"], v["ch7.mdp.hard_gap"] = state_name(d["states"][hard]), vn(gaps[hard], 4)
    pre = {int(Q[s].argmax()) for s in (2, 3, 4, 5)}
    normal = {int(Q[s].argmax()) for s in (0, 1)}
    v["ch7.mdp.policy_text"] = (
        f"chính sách tối ưu là **{M.ACTIONS_SHORT[normal.pop()]}** cho người có đường huyết bình thường và "
        f"**{M.ACTIONS_SHORT[pre.pop()]}** cho mọi trạng thái tiền tiểu đường"
        if len(pre) == 1 and len(normal) == 1 else
        "chính sách tối ưu thay đổi theo từng trạng thái (cột π∗ của bảng giá trị tối ưu)")

    finals = [log[-1] for log in ql["logs"]]
    v["ch7.ql.episodes"] = vn_int(ql["episodes"])
    v["ch7.ql.seeds"] = ql["seeds"]
    v["ch7.ql.err"] = vn(np.mean([f["max_abs_error"] for f in finals]), 3)
    v["ch7.ql.match"] = vn_pct(np.mean([f["policy_match"] for f in finals]))
    v["ch7.ql.loss"] = vn(np.mean([f["value_loss"] for f in finals]), 4)
    v["ch7.ql.exact"] = sum(f["policy_match"] == 1.0 for f in finals)
    v["ch7.ql.loss_pct"] = vn_pct(np.mean([f["value_loss"] for f in finals]) / V.mean(), 2)
    first_ok = [next((r["episode"] for r in log if r["value_loss"] < 0.01), None) for log in ql["logs"]]
    v["ch7.ql.ep_loss001"] = vn_int(np.median([x for x in first_ok if x])) if any(first_ok) else "chưa đạt"
    opt = d["policy"]
    wrong = sorted({state_name(d["states"][s]) for pol in ql["policies"] for s, a in enumerate(pol) if a != opt[s]})
    v["ch7.ql.discussion"] = (
        ("Mọi lựa chọn khác π∗ đều rơi vào " + ("trạng thái " if len(wrong) == 1 else "các trạng thái ")
         + "; ".join(f"*{w}*" for w in wrong)
         + f", nơi hai hành động tốt nhất chỉ chênh nhau {v['ch7.mdp.hard_gap']} điểm giá trị, nhỏ hơn sai số ước lượng "
         f"còn lại ({v['ch7.ql.err']}); với lượng mẫu hữu hạn, Q-learning không phân biệt được hai lựa chọn gần như "
         "tương đương này. Ở các trạng thái tiền tiểu đường, nơi chênh lệch lớn, cả "
         f"{ql['seeds']} seed đều chọn đúng. " if wrong else "Mọi seed đều học đúng chính sách tối ưu. ")
        + f"Hệ quả thực tế rất nhỏ: mất mát giá trị lớn nhất khi dùng chính sách học được chỉ {v['ch7.ql.loss']} "
        f"({v['ch7.ql.loss_pct']} giá trị trung bình) và lần đầu xuống dưới 0,01 sau khoảng {v['ch7.ql.ep_loss001']} tập "
        "(trung vị các seed); sau đó dao động quanh mức này vì chính sách ở trạng thái khó còn đổi qua lại (Hình 7.6c). "
        "Điều này minh họa một đặc điểm chung của RL: học nhanh phần quyết định quan trọng, chậm ở phần quyết định "
        "ít ảnh hưởng.")

    rows = d["comparison"]
    t["ch7.mdp_compare"] = md_table(
        ["Chính sách", "V(s₀) (s₀ = tiền TĐ nặng, BMI ≥ 30)", "V trung bình 6 trạng thái", "Đã mắc TĐ sau 3 năm",
         "Đã mắc TĐ sau 10 năm"],
        [[r["policy"], vn(r["value_start"], 3), vn(r["value_mean"], 3), vn_pct(r["incidence_3y"]), vn_pct(r["incidence_10y"])]
         for r in rows])
    by = {r["policy"]: r for r in rows}
    dpp = d["dpp_reference"]["incidence_3y"]
    diffs = [100 * (dpp[n] - by[n]["incidence_3y"]) for n in dpp]
    v["ch7.mdp.calib_text"] = (
        f"Thứ tự và khoảng cách giữa ba chính sách khớp với DPP; mức tuyệt đối của mô hình thấp hơn "
        f"{vn(min(diffs), 1)}–{vn(max(diffs), 1)} điểm phần trăm, chủ yếu vì mô hình cho phép người bệnh cải thiện "
        "mức đường huyết và giảm cân trong ba năm, trong khi người tham gia DPP đều đã có rối loạn dung nạp glucose. "
        "Như vậy phần lấy từ DPP được tái hiện ở mức chấp nhận được cho mục đích minh họa.")
    for key, name in (("monitor", "Luôn theo dõi"), ("met", "Luôn metformin"), ("life", "Luôn lối sống tích cực"),
                      ("opt", "Tối ưu π∗ (value iteration)")):
        v[f"ch7.mdp.inc3_{key}"] = vn_pct(by[name]["incidence_3y"])
        v[f"ch7.mdp.inc10_{key}"] = vn_pct(by[name]["incidence_10y"])
    t["ch7.mdp_sens"] = md_table(
        ["Chi phí lối sống tích cực"] + [s.split(" (")[0] + ", " + w for s in M.GLYCEMIA for w in M.WEIGHT],
        [[vn(s["intensive_cost"], 2)] + s["policy"] for s in d["sensitivity"]])
    sens = d["sensitivity"]
    life = "lối sống tích cực"
    v["ch7.mdp.sens_text"] = (
        f"Khi chi phí thấp ({vn(sens[0]['intensive_cost'], 2)}), chương trình lối sống tích cực được chọn ở "
        f"{sum(a == life for a in sens[0]['policy'])}/6 trạng thái; khi chi phí cao ({vn(sens[-1]['intensive_cost'], 2)}), "
        f"nó chỉ còn được chọn ở {sum(a == life for a in sens[-1]['policy'])}/6 trạng thái (nhóm nguy cơ cao nhất) và "
        "metformin thay thế ở các trạng thái tiền tiểu đường còn lại. Quyết định ở nhóm tiền tiểu đường nặng, béo phì "
        "ổn định nhất vì lợi ích giảm nguy cơ ở đó lớn hơn nhiều so với chi phí; đây là kiểu phân tích độ nhạy mà một agent "
        "tư vấn thực tế cần làm trước khi đưa ra khuyến nghị.")


# ------------------------------------------------------------------------------------------------ ba kiến trúc MAS
def mas_values(v: dict, t: dict) -> None:
    d = load("mas")
    m = lambda res, arch, key: res[arch][key]["mean"]                     # noqa: E731
    rows = []
    for s in (d["scale"][0], d["scale"][-1]):            # quy mô nhỏ nhất và lớn nhất; đủ 4 mức ở Hình 7.3
        for arch in ARCHS:
            r = s["results"]
            rows.append([f"{s['n_agents']} agent, {vn_int(s['n_patients'])} bệnh nhân", SHORT[arch],
                         vn(m(r, arch, "makespan"), 1), vn_int(m(r, arch, "messages")),
                         vn_int(m(r, arch, "coordinator_load")), vn_int(m(r, arch, "peak_node_load"))])
    t["ch7.mas_scale"] = md_table(["Quy mô", "Kiến trúc", "Thời gian hoàn thành", "Tổng thông điệp",
                                   "Tải nút điều phối bận nhất", "Tải nút bận nhất (mọi agent)"], rows)
    rows = []
    for f in d["failures"]:
        for arch in ARCHS:
            r = f["results"]
            rows.append([vn_pct(f["crash_fraction"], 0), SHORT[arch], vn_pct(m(r, arch, "completion")),
                         vn(m(r, arch, "makespan"), 1), vn_int(m(r, arch, "messages"))])
    t["ch7.mas_fail"] = md_table(["Agent thực thi hỏng", "Kiến trúc", "Tỉ lệ hoàn thành", "Thời gian hoàn thành",
                                  "Tổng thông điệp"], rows)
    c = d["coordinator_crash"]
    t["ch7.mas_coord"] = md_table(
        ["Kiến trúc", "Nút bị hỏng", "Tỉ lệ hoàn thành", "Thời gian hoàn thành (bệnh nhân xong)"],
        [[SHORT[a], node, vn_pct(m(c, a, "completion")), vn(m(c, a, "makespan"), 1)] for a, node in
         zip(ARCHS, ("coordinator duy nhất", "agent quản lý hồ sơ của 1 bệnh nhân", "trưởng nhóm 1 (cấp trên còn sống)"))])

    small, big = d["scale"][0], d["scale"][-1]
    base = d["failures"][0]["results"]
    for key, arch in (("cen", ARCHS[0]), ("dec", ARCHS[1]), ("hie", ARCHS[2])):
        v[f"ch7.mas.{key}.ms_small"] = vn(m(small["results"], arch, "makespan"), 1)
        v[f"ch7.mas.{key}.ms_big"] = vn(m(big["results"], arch, "makespan"), 1)
        v[f"ch7.mas.{key}.msg_small"] = vn_int(m(small["results"], arch, "messages"))
        v[f"ch7.mas.{key}.msg_big"] = vn_int(m(big["results"], arch, "messages"))
        v[f"ch7.mas.{key}.load_big"] = vn_int(m(big["results"], arch, "coordinator_load"))
        v[f"ch7.mas.{key}.peak_big"] = vn_int(m(big["results"], arch, "peak_node_load"))
        v[f"ch7.mas.{key}.coord_done"] = vn_pct(m(c, arch, "completion"))
        v[f"ch7.mas.{key}.coord_ms"] = vn(m(c, arch, "makespan"), 1)
        v[f"ch7.mas.{key}.ms0"] = vn(m(base, arch, "makespan"), 1)
        for f in d["failures"]:
            pct = int(round(100 * f["crash_fraction"]))
            v[f"ch7.mas.{key}.done{pct}"] = vn_pct(m(f["results"], arch, "completion"))
            v[f"ch7.mas.{key}.ms{pct}"] = vn(m(f["results"], arch, "makespan"), 1)
    fails = {int(round(100 * f["crash_fraction"])): f["results"] for f in d["failures"]}
    done = lambda pct, arch: vn_pct(m(fails[pct], arch, "completion"))                  # noqa: E731
    ms = lambda pct, arch: vn(m(fails[pct], arch, "makespan"), 1)                         # noqa: E731
    cen, dec, hie = ARCHS
    v["ch7.mas.fail_discussion"] = (
        f"Khi 25% agent thực thi hỏng, tập trung và phi tập trung vẫn xử lý xong {done(25, cen)} và {done(25, dec)} hồ sơ "
        f"nhờ cơ chế quá hạn – giao lại, đổi lại thời gian tăng (tập trung {ms(0, cen)} → {ms(25, cen)}, phi tập trung "
        f"{ms(0, dec)} → {ms(25, dec)}). Phi tập trung nhanh hơn một chút vì agent đã hỏng tự động không trả giá, còn "
        "coordinator chỉ biết khi quá hạn. Phân cấp chịu lỗi agent thực thi **kém nhất** "
        f"({done(25, hie)} ở mức 25%, {done(50, hie)} ở mức 50%): mỗi nhóm chỉ có 2 agent mỗi loại và trưởng nhóm không mượn "
        "agent của nhóm khác, nên nhóm mất hết agent một loại thì hồ sơ của nhóm bị kẹt; đây là mặt trái của cô lập theo "
        f"nhánh. Ở mức 75%, mọi kiến trúc đều giảm mạnh ({done(75, cen)}, {done(75, dec)}, {done(75, hie)}); thời gian ở mức "
        "này chỉ tính trên các hồ sơ xong nên nhỏ hơn, không có nghĩa là hệ nhanh hơn.")
    v["ch7.mas.big_agents"], v["ch7.mas.big_patients"] = big["n_agents"], vn_int(big["n_patients"])
    v["ch7.mas.small_agents"], v["ch7.mas.small_patients"] = small["n_agents"], vn_int(small["n_patients"])
    v["ch7.mas.msg_ratio_big"] = vn(m(big["results"], ARCHS[1], "messages") / m(big["results"], ARCHS[0], "messages"), 1)
    v["ch7.mas.seeds"] = d["seeds"]
    cfg = d["config"]
    v["ch7.mas.msg_cost"], v["ch7.mas.grace"] = vn(cfg["msg_cost"], 2), vn(cfg["grace"], 1)
    v["ch7.mas.bid_window"], v["ch7.mas.leader_timeout"] = vn(cfg["bid_window"], 1), vn(cfg["leader_timeout"], 1)


# ------------------------------------------------------------------------------------------------ mô hình tin cậy
def trust_values(v: dict, t: dict) -> None:
    d = load("trust")
    rows = []
    for scen, res in d["scenarios"].items():
        for mkey, label in T.METHODS.items():
            ph = res[mkey]["phases"]
            rows.append([scen, label] + [vn_pct(ph[p]) for p in PHASES])
    t["ch7.trust_phases"] = md_table(["Kịch bản", "Phương pháp"] + list(PHASES), rows)
    v["ch7.trust.seeds"] = d["seeds"]
    for skey, scen in (("honest", "Người giới thiệu trung thực"), ("liars", "3/5 người giới thiệu nói dối")):
        res = d["scenarios"][scen]
        for mkey in d["methods"]:
            for pkey, phase in zip(("cold", "mid", "late", "all"), PHASES):
                v[f"ch7.trust.{skey}.{mkey}.{pkey}"] = vn_pct(res[mkey]["phases"][phase])
    res = d["scenarios"]["3/5 người giới thiệu nói dối"]["combo_full"]
    trust, cred = np.array(res["trust_mean"]), np.array(res["credibility_mean"])
    s1 = d["advisors"].index("S1")
    v["ch7.trust.s1_before"] = vn(trust[d["switch_round"] - 1, s1], 2)
    below = np.where(trust[d["switch_round"]:, s1] < 0.5)[0]
    v["ch7.trust.s1_cross"] = vn_int(below[0] + 1) if len(below) else "hơn 150"
    v["ch7.trust.s1_end"] = vn(trust[-1, s1], 2)
    liar_cred = cred[:, [2, 3, 4]].mean(axis=1)
    v["ch7.trust.liar_cred_10"] = vn(liar_cred[9], 2)
    v["ch7.trust.honest_cred_10"] = vn(cred[9, [0, 1]].mean(), 2)
    v["ch7.trust.l1_start"] = vn(trust[0, d["advisors"].index("L1")], 2)
    ph = lambda scen, mkey, pkey: v[f"ch7.trust.{scen}.{mkey}.{pkey}"]                   # noqa: E731
    overall = [r[mk]["phases"]["Toàn bộ 300 ca"] for r in d["scenarios"].values() for mk in d["methods"] if mk != "random"]
    spread = vn(100 * (max(overall) - min(overall)), 1)
    v["ch7.trust.discussion"] = (
        f"**Tin cậy kinh nghiệm tạo khác biệt lớn nhất**: hỏi ngẫu nhiên chỉ đúng {ph('honest', 'random', 'all')} số ca, còn "
        f"chỉ dùng tin cậy kinh nghiệm đã đạt {ph('honest', 'exp_flat', 'all')} (trung bình đều) và "
        f"{ph('honest', 'exp_decay', 'all')} (trọng số giảm dần), vì agent nói dối bị loại khỏi nhóm được hỏi. "
        f"**Trọng số giảm dần phát hiện agent đổi hành vi**: sau khi S1 chuyển sang nói dối, trung bình đều chỉ đạt "
        f"{ph('honest', 'exp_flat', 'late')} so với {ph('honest', 'exp_decay', 'late')}; tin cậy của S1 từ "
        f"{v['ch7.trust.s1_before']} xuống dưới 0,5 sau {v['ch7.trust.s1_cross']} ca (Hình 7.8a). "
        f"**Uy tín giúp giai đoạn khởi đầu lạnh nếu người giới thiệu trung thực**: 30 ca đầu tăng từ "
        f"{ph('honest', 'exp_decay', 'cold')} lên {ph('honest', 'combo_full', 'cold')}. Khi 3/5 người giới thiệu nói dối, tin "
        f"tất cả làm 30 ca đầu tụt xuống {ph('liars', 'combo_naive', 'cold')} (lúc đầu L1 được tin tới "
        f"{v['ch7.trust.l1_start']}); đánh giá người giới thiệu kéo lên {ph('liars', 'combo_full', 'cold')}, vì sau 10 ca độ "
        f"đáng tin của phòng khám nói dối chỉ còn {v['ch7.trust.liar_cred_10']} so với {v['ch7.trust.honest_cred_10']} của "
        "phòng khám trung thực (Hình 7.8b). Cơ chế này không giúp được những ca đầu tiên, khi chưa có kinh nghiệm để đối "
        f"chiếu, nên vẫn thấp hơn một chút so với không dùng tham chiếu ({ph('liars', 'exp_decay', 'cold')}): khi đa số người "
        "giới thiệu nói dối, nó chỉ hạn chế được thiệt hại. Trên toàn 300 ca, các phương pháp có dùng tin cậy chênh nhau trong "
        f"khoảng {spread} điểm phần trăm vì sau giai đoạn đầu kinh nghiệm trực tiếp chiếm trọng số lớn, đúng như thiết kế "
        "wₑ = n/(n + κ) của (7.13).")
    p = d["params"]
    v["ch7.trust.window"], v["ch7.trust.rho"], v["ch7.trust.kappa"] = p["window"], vn(p["rho"], 1), vn(p["kappa"], 0)
    v["ch7.trust.eps"] = vn(p["epsilon"], 1)


# ------------------------------------------------------------------------------------------------ vết FIPA-ACL
def trace_values(v: dict, t: dict) -> None:
    d = load("acl_trace")
    msgs = [m for m in d["messages"] if m["conversation_id"] == "case-0-step-1"]
    groups = []                       # gộp các thông điệp phát cùng lúc, cùng loại, cùng người gửi (ví dụ cfp × 3)
    for m in msgs:
        last = groups[-1] if groups else None
        if last and (last["time"], last["performative"], last["sender"], last["content"]) == \
                (m["time"], m["performative"], m["sender"], m["content"]) and m["performative"] != "propose":
            last["receivers"].append(m["receiver"])
        else:
            groups.append({**m, "receivers": [m["receiver"]]})
    t["ch7.cnp_trace"] = md_table(
        ["#", "Thời điểm", "performative", "sender → receiver", "content"],
        [[k + 1, vn(g["time"], 2), f"`{g['performative']}`", f"{g['sender']} → {', '.join(g['receivers'])}",
          "`" + json.dumps(g["content"], ensure_ascii=False).replace("|", "/") + "`"] for k, g in enumerate(groups)])
    v["ch7.trace.n_step1"] = len(msgs)
    accepts = [m for m in msgs if m["performative"] == "accept-proposal"]
    first, second = accepts[0], accepts[-1]
    eta_first = next(m["content"]["eta"] for m in msgs if m["performative"] == "propose" and m["sender"] == first["receiver"])
    recfp = next(m for m in msgs if m["performative"] == "cfp" and m["time"] > first["time"])
    bidders2 = [m["sender"] for m in msgs if m["performative"] == "propose" and m["time"] > recfp["time"]]
    done_msg = next(m for m in msgs if m["performative"] == "inform-done")
    v["ch7.trace.discussion"] = (
        f"Vết cho thấy đủ bốn bước của Contract Net và nhánh lỗi. Ở vòng đầu, `{first['receiver']}` trả giá tốt "
        f"nhất (xong dự kiến lúc {vn(eta_first, 2)}) nên nhận `accept-proposal`, hai agent kia nhận `reject-proposal`. Agent "
        f"này hỏng trong lúc làm nên không có `inform-done`; agent quản lý hồ sơ chờ thêm khoảng quá hạn và lúc "
        f"{vn(recfp['time'], 2)} phát `cfp` lần hai. Chỉ {len(bidders2)} agent còn sống trả giá "
        f"({', '.join(bidders2)}); `{second['receiver']}` thắng thầu và báo `inform-done` lúc {vn(done_msg['time'], 2)}. "
        "Mọi thông điệp mang cùng `conversation-id` nên agent quản lý ghép đúng đề nghị với lời mời dù nhiều cuộc đấu thầu "
        "diễn ra đồng thời; việc tự phục hồi không cần nút trung tâm nào biết agent đã hỏng.")
    v["ch7.trace.n_total"] = d["n_messages"]
    v["ch7.trace.by_perf"] = ", ".join(f"{n} `{p}`" for p, n in sorted(d["by_performative"].items(), key=lambda x: -x[1]))
    first = next(m for m in d["messages"] if m["performative"] == "cfp")
    keys = ("performative", "sender", "receiver", "content", "conversation_id", "protocol", "language", "ontology")
    v["ch7.trace.example"] = "; ".join(f"`{k}` = {json.dumps(first[k], ensure_ascii=False)}" for k in keys)


def values() -> tuple[dict, dict]:
    v, t = {}, {}
    for fn in (mdp_values, mas_values, trust_values, trace_values):
        fn(v, t)
    return v, t
