"""Khảo sát các bộ dữ liệu của từng chương: vài mẫu thật, phân bố, và thí nghiệm "luật chuyên gia so với học từ dữ liệu" của Chương 1.

`python -m tieuluan.report.datasets` đọc dữ liệu gốc, vẽ hình vào figures/tieuluan/<chương>/ và ghi
results/tieuluan/datasets.json; lúc dựng báo cáo chỉ đọc tệp JSON này nên không cần dữ liệu gốc.
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common.paths import PROCESSED, RESULTS
from tieuluan.common.plotting import INK2, MUTED, SERIES, save
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

JSON = RESULTS / "tieuluan" / "datasets.json"
A1C_BANDS = [("bình thường (< 5,7%)", 0, 5.7), ("tiền tiểu đường (5,7–6,4%)", 5.7, 6.5), ("tiểu đường (≥ 6,5%)", 6.5, 99)]


def comma(ax, axis: str = "y") -> None:
    """Đổi dấu chấm thập phân trên trục sang dấu phẩy."""
    getattr(ax, f"{axis}axis").set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}".replace(".", ",")))


# ------------------------------------------------------------------------------------------------ Chương 1
def rule_score(df: pd.DataFrame) -> pd.Series:
    """Luật chuyên gia: đếm yếu tố nguy cơ (tuổi ≥ 45, BMI ≥ 25, huyết áp cao, ít vận động)."""
    return sum(df[c].fillna(0).astype(int) for c in ("old", "overweight", "high_bp", "inactive"))


def chapter1() -> dict:
    """So luật "từ 3 yếu tố trở lên là nguy cơ cao" với hồi quy logistic học trên đúng bốn yếu tố đó."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import train_test_split
    b = pd.read_csv(PROCESSED / "brfss2025.csv")
    n = pd.read_csv(PROCESSED / "nhanes_2021_2023.csv")
    n = n[(n.age >= 20) & n.hba1c.notna()]
    yes = lambda s: s.map({"yes": 1, "no": 0, 1: 1, 0: 0, True: 1, False: 0})      # noqa: E731
    sets = {
        "BRFSS 2025": pd.DataFrame({"old": b.age_code >= 6, "overweight": b.bmi >= 25, "high_bp": yes(b.high_blood_pressure),
                                    "inactive": yes(b.physical_activity).eq(0), "y": b.diabetes_status.eq("yes")}),
        "NHANES 2021–2023": pd.DataFrame({"old": n.age >= 45, "overweight": n.bmi >= 25, "high_bp": yes(n.told_high_bp),
                                          "inactive": yes(n.physically_active).eq(0),
                                          "y": (n.diagnosed_diabetes == 1) | (n.undiagnosed_diabetes == 1)})}
    rows = []
    for name, df in sets.items():
        X, y = df[["old", "overweight", "high_bp", "inactive"]].fillna(0).astype(int), df.y.astype(int)
        Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.3, stratify=y, random_state=42)
        s, p = rule_score(Xte), LogisticRegression().fit(Xtr, ytr).predict_proba(Xte)[:, 1]
        cut = np.quantile(p, 1 - (s >= 3).mean())                                   # logistic báo động cùng số người như luật
        for method, score, alarm in (("Luật: từ 3 yếu tố", s, s >= 3), ("Hồi quy logistic", p, p >= cut)):
            rows.append({"set": name, "n_test": len(yte), "method": method, "auc": roc_auc_score(yte, score), "alarm": float(alarm.mean()),
                         "recall": recall_score(yte, alarm), "precision": precision_score(yte, alarm)})
    age = b[b.diabetes_status.isin(["yes", "no", "prediabetes"])].groupby("age_group").diabetes_status.apply(lambda s: s.eq("yes").mean())
    fig, (a, c) = plt.subplots(1, 2, figsize=(12, 3.7))
    a.bar([g.replace("+", " trở lên") for g in age.index], 100 * age.values, color=SERIES[0], width=0.75)
    a.tick_params(axis="x", rotation=45)
    a.set(ylabel="Tỉ lệ đã chẩn đoán tiểu đường (%)", title="(a) BRFSS 2025: tỉ lệ tiểu đường theo nhóm tuổi")
    c.hist(n.hba1c.clip(upper=11), bins=np.arange(4, 11.2, 0.2), color=SERIES[2])
    for x in (5.7, 6.5):
        c.axvline(x, color=INK2, ls="--", lw=1.2)
        c.text(x + 0.05, c.get_ylim()[1] * 0.93, str(x).replace(".", ",") + "%", color=INK2, fontsize=9)
    c.set(xlabel="A1C (%)", ylabel="Số người", title="(b) NHANES 2021–2023: phân bố A1C và hai ngưỡng ADA")
    save(fig, "ch1_overview", "ch1_datasets")
    bands = {k: float(((n.hba1c >= lo) & (n.hba1c < hi)).mean()) for k, lo, hi in A1C_BANDS}
    bs = b.dropna(subset=["bmi"]).sample(4, random_state=3)[["age_group", "sex", "bmi", "high_blood_pressure", "physical_activity", "diabetes_status"]]
    ns = n.dropna(subset=["bmi", "fasting_glucose"]).sample(4, random_state=5)[["age", "sex", "bmi", "hba1c", "fasting_glucose", "diabetes_status"]]
    return {"rules": rows, "bands": bands, "n_brfss": len(b), "n_nhanes": len(n), "cols_brfss": b.shape[1], "cols_nhanes": n.shape[1],
            "rate_brfss": float(b.diabetes_status.eq("yes").mean()), "undiagnosed": int(n.undiagnosed_diabetes.sum()),
            "age_min": float(age.min()), "age_max": float(age.max()), "sample_brfss": bs.astype(str).values.tolist(),
            "sample_nhanes": ns.astype(str).values.tolist()}


# ------------------------------------------------------------------------------------------------ Chương 2
def chapter2() -> dict:
    from tieuluan.ch2_ml import data as D
    from tieuluan.ch2_ml.exp_deep import load_nhanes_table
    b, n = D.load_brfss(2025), load_nhanes_table()
    fig, (a, c) = plt.subplots(1, 2, figsize=(12, 3.7))
    groups = b.diabetes_status.value_counts(normalize=True)[["no", "yes", "prediabetes", "gestational_only"]]
    bars = a.bar(["không", "tiểu đường", "tiền\ntiểu đường", "chỉ khi\nmang thai"], 100 * groups.values, color=[MUTED, *SERIES[:3]], width=0.6)
    a.bar_label(bars, [vn_pct(v) for v in groups.values], fontsize=9)
    a.set(ylabel="% người trả lời", title="(a) BRFSS 2025: phân bố nhãn")
    for k, (label, name) in enumerate(((0, "không tiểu đường"), (1, "tiểu đường"))):
        c.hist(n.bmi[n.y == label].dropna(), bins=np.arange(15, 60, 2), density=True, alpha=0.65, color=SERIES[k], label=name)
    c.set(xlabel="BMI", ylabel="Mật độ", title="(b) NHANES 2021–2023: BMI theo nhãn")
    c.legend()
    comma(c)
    save(fig, "ch2_ml", "ch2_datasets")
    house = pd.read_csv(D.HOUSE_CSV, nrows=400_000).dropna(subset=["price", "bed", "bath", "house_size", "prev_sold_date"]).sample(3, random_state=1)
    cols = ["city", "state", "bed", "bath", "house_size", "status", "price"]
    s = n.dropna(subset=["bmi", "waist_cm", "sbp"]).groupby("y").sample(2, random_state=4)[["age", "sex", "bmi", "waist_cm", "sbp", "hba1c", "y"]]
    return {"n_nhanes": len(n), "rate_nhanes": float(n.y.mean()), "sample_house": house[cols].astype(str).values.tolist(),
            "sample_nhanes": s.astype(str).values.tolist(), "bmi_median": n.groupby("y").bmi.median().tolist()}


# ------------------------------------------------------------------------------------------------ Chương 3
def chapter3() -> dict:
    from tieuluan.ch3_cnn import data as D
    sets = {"Fashion-MNIST": D.load_fashion_mnist(), "CIFAR-10": D.load_cifar10(), "DermaMNIST": D.load_medmnist("dermamnist", 28)}
    fig = plt.figure(figsize=(13, 4.6))
    grid = fig.add_gridspec(3, 14, width_ratios=[1] * 8 + [0.9] + [1.0] * 5, hspace=0.55)
    out = {}
    for r, (name, d) in enumerate(sets.items()):
        x, y = d["train"]
        for c in range(min(8, len(d["classes"]))):
            ax = fig.add_subplot(grid[r, c])
            img = x[np.flatnonzero(y == c)[0]]
            ax.imshow(img[0] if len(img) == 1 else img.transpose(1, 2, 0), cmap="gray_r")
            ax.axis("off")
            if c == 0:
                ax.set_title(name, loc="left", fontsize=10)
        counts = np.bincount(np.concatenate([d[k][1] for k in ("train", "val", "test")]), minlength=len(d["classes"]))
        ax = fig.add_subplot(grid[r, 9:])
        ax.bar(range(len(counts)), counts, color=SERIES[r])
        ax.set_xticks(range(len(counts)))
        ax.set_ylabel("Số ảnh", fontsize=8)
        ax.tick_params(labelsize=8)
        if r == 2:
            ax.set_xlabel("Mã lớp")
        pixels = x[:2000].astype(np.float64) / 255
        out[name] = {"counts": counts.tolist(), "mean": float(pixels.mean()), "std": float(pixels.std()), "classes": d["classes"],
                     "shape": list(x.shape[1:]), "row": (x[0, 0, x.shape[2] // 2, 10:18]).tolist(), "label": d["classes"][int(y[0])]}
    save(fig, "ch3_cnn", "ch3_datasets")
    return out


# ------------------------------------------------------------------------------------------------ Chương 4
def chapter4() -> dict:
    from tieuluan.ch4_rnn import data as D
    from tieuluan.ch4_rnn import data_series as S
    cgm, pm, px = S.load_cgm(), S.load_pm25(), D.load_prices()
    fig, axes = plt.subplots(2, 3, figsize=(13, 5.8))
    day = cgm.groupby("subject").head(96 * 4)
    order = ["khỏe mạnh", "tiền tiểu đường", "tiểu đường"]
    for k, g in enumerate(order):
        one = day[day.group == g]
        one = one[one.subject == one.subject.iloc[0]].iloc[96:288]
        axes[0, 0].plot(np.arange(len(one)) / 4, one.glucose, color=SERIES[k], lw=1.5, label=g)
        axes[1, 0].hist(cgm.glucose[cgm.group == g].dropna(), bins=np.arange(40, 320, 8), density=True, alpha=0.55, color=SERIES[k], label=g)
    axes[0, 0].set(title="CGMacros: 48 giờ của ba người", xlabel="Giờ", ylabel="Đường huyết (mg/dL)")
    axes[1, 0].set(xlabel="Đường huyết (mg/dL)", ylabel="Mật độ")
    axes[0, 0].legend(fontsize=8)
    last = pm[(pm.time >= "2026-11-21") & (pm.time < "2026-12-05")]
    axes[0, 1].plot(last.time, last.pm25, color=SERIES[3], lw=1.2)
    axes[0, 1].set(title="PM2.5 Hà Nội: hai tuần cuối 11/2026", ylabel="PM2.5 (µg/m³)")
    axes[0, 1].tick_params(axis="x", rotation=30)
    axes[1, 1].hist(pm.pm25, bins=np.arange(0, 200, 5), density=True, color=SERIES[3])
    axes[1, 1].set(xlabel="PM2.5 (µg/m³)", ylabel="Mật độ")
    fpt = px[(px.ticker == "FPT.VN") & (px.date >= "2025-01-01")]
    axes[0, 2].plot(fpt.date, 100 * fpt.log_return, color=SERIES[6], lw=0.9)
    axes[0, 2].set(title="Cổ phiếu FPT: lợi suất ngày 2025–2026", ylabel="Lợi suất (%)")
    axes[0, 2].tick_params(axis="x", rotation=30)
    ret = 100 * px.log_return[~px.suspect_jump].dropna()
    axes[1, 2].hist(ret, bins=np.arange(-8, 8.2, 0.25), density=True, color=SERIES[6])
    axes[1, 2].set(xlabel="Lợi suất ngày, 19 mã (%)", ylabel="Mật độ")
    for ax in axes[1]:
        comma(ax)
    fig.tight_layout()
    save(fig, "ch4_rnn", "ch4_datasets")
    lag = lambda s, k: float(s.autocorr(k))                                         # noqa: E731
    ac_cgm = float(np.nanmean([lag(g.glucose, 2) for _, g in cgm.groupby("subject")]))
    ac_ret = float(np.mean([lag(g.log_return.dropna(), 1) for _, g in px[~px.suspect_jump].groupby("ticker")]))
    seg = cgm[(cgm.group == "tiểu đường")].iloc[200:208]
    return {"cgm": {"n": int(cgm.glucose.notna().sum()), "people": int(cgm.subject.nunique()), "ac": ac_cgm, "floor": float((cgm.glucose <= 40.5).mean()), "sample": seg.glucose.tolist(),
                    "subject": int(seg.subject.iloc[0]),
                    "groups": {g: {"people": int(cgm.subject[cgm.group == g].nunique()), "mean": float(cgm.glucose[cgm.group == g].mean()),
                                   "sd": float(cgm.glucose[cgm.group == g].std())} for g in order}},
            "pm25": {"n": len(pm), "mean": float(pm.pm25.mean()), "sd": float(pm.pm25.std()), "max": float(pm.pm25.max()),
                     "ac": lag(pm.set_index("time").pm25.asfreq("h"), 6), "sample": pm.pm25[pm.time >= "2026-12-01 07:00"].head(8).tolist(),
                     "over50": float((pm.set_index("time").pm25.resample("D").mean() > 50).mean())},
            "stocks": {"n": len(px), "sd": float(ret.std()), "ac": ac_ret, "kurt": float(ret.kurt()),
                       "sample": (100 * px[px.ticker == "FPT.VN"].log_return.tail(8)).tolist()}}


# ------------------------------------------------------------------------------------------------ Chương 5, 6
def chapter56() -> dict:
    p = pd.read_csv(PROCESSED / "primekg_diabetes_subgraph.csv")
    m = pd.read_csv(PROCESSED / "pubmed_diabetes_2024_2026.csv")
    q = pd.read_csv(PROCESSED / "medquad_diabetes_qa.csv")
    fig, axes = plt.subplots(1, 3, figsize=(14, 4.2))
    rel = p.relation.value_counts()[::-1]
    axes[0].barh(rel.index, rel.values, color=SERIES[0])
    axes[0].set(title="(a) PrimeKG: số cạnh theo quan hệ")
    axes[0].tick_params(labelsize=8)
    topics = m.topic.value_counts()
    vi = {"Type 2": "Típ 2", "Type 1": "Típ 1", "Gestational": "Thai kỳ", "Prediabetes": "Tiền tiểu đường"}
    axes[1].bar([vi.get(t, t) for t in topics.index], topics.values, color=SERIES[1], width=0.6)
    axes[1].set(title="(b) PubMed: số bài theo chủ đề")
    words = q.answer.str.split().str.len()
    axes[2].hist(words.clip(upper=800), bins=np.arange(0, 820, 40), color=SERIES[2])
    axes[2].set(title="(c) MedQuAD: độ dài câu trả lời", xlabel="Số từ (gộp từ 800 trở lên)", ylabel="Số câu")
    fig.tight_layout()
    save(fig, "ch5_kg_rag", "ch5_datasets")
    deg = pd.concat([p.head_id, p.tail_id]).value_counts()
    kinds = pd.concat([p[["head_id", "head_type"]].set_axis(["i", "t"], axis=1), p[["tail_id", "tail_type"]].set_axis(["i", "t"], axis=1)]).drop_duplicates("i")
    pick = pd.concat([p[p.relation == r].head(1) for r in ("TREATS", "CONTRAINDICATED_FOR", "TARGETS")])
    art = m.dropna(subset=["abstract"]).iloc[5]
    ask = q[q.question.str.len() < 90].iloc[10]
    return {"primekg": {"nodes": int(kinds.shape[0]), "edges": len(p), "types": kinds.t.value_counts().to_dict(), "relations": p.relation.value_counts().to_dict(),
                        "mean_degree": float(deg.mean()), "median_degree": float(deg.median()), "hub": [p.head_name[p.head_id == deg.index[0]].iloc[0] if (p.head_id == deg.index[0]).any() else p.tail_name[p.tail_id == deg.index[0]].iloc[0], int(deg.iloc[0])],
                        "sample": pick[["head_name", "head_type", "relation", "tail_name", "tail_type"]].values.tolist()},
            "pubmed": {"n": len(m), "topics": topics.to_dict(), "sample": [str(art.pmid), str(art.topic), str(art.year), str(art.title)[:110]]},
            "medquad": {"n": len(q), "median_words": float(words.median()), "sample": [str(ask.qtype), str(ask.question), str(ask.answer)[:130]]}}


# ------------------------------------------------------------------------------------------------ Chương 7
def chapter7() -> dict:
    """Đưa người thật trong NHANES vào không gian trạng thái của MDP để xem chính sách tối ưu khuyên gì cho từng nhóm."""
    from tieuluan.ch7_agents import mdp as M
    n = pd.read_csv(PROCESSED / "nhanes_2021_2023.csv")
    n = n[(n.age >= 20) & n.hba1c.notna() & n.bmi.notna() & (n.hba1c < 6.5) & (n.diagnosed_diabetes == 0)]
    g = np.digitize(n.hba1c, [5.7, 6.0])
    s = 2 * g + (n.bmi >= 30).astype(int)
    model = M.build_mdp()
    V = M.value_iteration(model)
    values = np.asarray(V["V"])
    policy = M.q_from_v(model, values).argmax(1)
    counts = np.bincount(s, minlength=6)
    fig, ax = plt.subplots(figsize=(9, 3.4))
    colors = [SERIES[a] for a in policy]
    bars = ax.barh(M.STATES[::-1], counts[::-1], color=colors[::-1])
    ax.bar_label(bars, [f"{vn_int(c)} người – {M.ACTIONS_SHORT[a]}" for c, a in zip(counts[::-1], policy[::-1])], padding=4, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.35)
    ax.set(xlabel="Số người NHANES 2021–2023 chưa mắc tiểu đường")
    save(fig, "ch7_agents", "ch7_nhanes_states")
    sample = n.assign(s=s).sample(4, random_state=2)
    return {"n": len(n), "counts": counts.tolist(), "states": M.STATES, "policy": [M.ACTIONS[a] for a in policy],
            "sample": [[str(r.age), "nam" if r.sex == "male" else "nữ", vn(r.hba1c, 1), vn(r.bmi, 1), M.STATES[r.s], M.ACTIONS[policy[r.s]]] for r in sample.itertuples()]}


# ------------------------------------------------------------------------------------------------ đọc lúc dựng báo cáo
VI = {"male": "nam", "female": "nữ", "yes": "có", "no": "không", "prediabetes": "tiền tiểu đường", "normal": "bình thường", "diabetes": "tiểu đường",
      "gestational_only": "chỉ khi mang thai", "nan": "–", "for_sale": "đang rao", "sold": "đã bán", "undiagnosed": "chưa chẩn đoán",
      "diagnosed": "đã chẩn đoán", "1.0": "có", "0.0": "không", "diagnosed_diabetes": "đã chẩn đoán", "undiagnosed_diabetes": "chưa chẩn đoán"}


def cell(x: str) -> str:
    return VI.get(x, x.replace(".", ",") if x.replace(".", "", 1).isdigit() else x)


def values() -> tuple[dict, dict]:
    d = json.loads(JSON.read_text(encoding="utf-8"))
    v, t = {}, {}
    c1 = d["ch1"]
    t["d1.brfss"] = md_table(["Nhóm tuổi", "Giới", "BMI", "Huyết áp cao", "Có vận động", "Nhãn: tiểu đường"], [[cell(x) for x in r] for r in c1["sample_brfss"]])
    t["d1.nhanes"] = md_table(["Tuổi", "Giới", "BMI", "A1C (%)", "Đường huyết đói (mg/dL)", "Nhãn theo xét nghiệm"], [[cell(x) for x in r] for r in c1["sample_nhanes"]])
    t["d1.rules"] = md_table(["Bộ dữ liệu", "Phương pháp", "AUC", "Tỉ lệ bị báo động", "Recall", "Precision"],
                             [[r["set"], r["method"], vn(r["auc"]), vn_pct(r["alarm"]), vn_pct(r["recall"]), vn_pct(r["precision"])] for r in c1["rules"]])
    for k, r in zip(("b.rule", "b.lr", "n.rule", "n.lr"), c1["rules"]):
        v |= {f"d1.{k}.auc": vn(r["auc"]), f"d1.{k}.recall": vn_pct(r["recall"]), f"d1.{k}.precision": vn_pct(r["precision"]), f"d1.{k}.alarm": vn_pct(r["alarm"])}
    bands = list(c1["bands"].values())
    v |= {"d1.n_brfss": vn_int(c1["n_brfss"]), "d1.n_nhanes": vn_int(c1["n_nhanes"]), "d1.cols_brfss": c1["cols_brfss"], "d1.cols_nhanes": c1["cols_nhanes"],
          "d1.rate_brfss": vn_pct(c1["rate_brfss"]), "d1.undiagnosed": vn_int(c1["undiagnosed"]), "d1.age_min": vn_pct(c1["age_min"]), "d1.age_max": vn_pct(c1["age_max"]),
          "d1.band_normal": vn_pct(bands[0]), "d1.band_pre": vn_pct(bands[1]), "d1.band_diab": vn_pct(bands[2])}
    c2 = d["ch2"]
    t["d2.house"] = md_table(["Thành phố", "Bang", "Phòng ngủ", "Phòng tắm", "Diện tích (ft²)", "Trạng thái", "Giá (USD) – đầu ra"],
                             [[r[0], r[1], *[vn_int(float(x)) for x in r[2:5]], cell(r[5]), vn_int(float(r[6]))] for r in c2["sample_house"]])
    t["d2.nhanes"] = md_table(["Tuổi", "Giới", "BMI", "Vòng eo (cm)", "Huyết áp tâm thu", "A1C (chỉ để gán nhãn)", "Đầu ra y"], [[cell(x) if i < 6 else x for i, x in enumerate(r)] for r in c2["sample_nhanes"]])
    v |= {"d2.n_nhanes": vn_int(c2["n_nhanes"]), "d2.rate_nhanes": vn_pct(c2["rate_nhanes"]), "d2.bmi0": vn(c2["bmi_median"][0], 1), "d2.bmi1": vn(c2["bmi_median"][1], 1)}
    c3 = d["ch3"]
    t["d3.stats"] = md_table(["Bộ", "Một ảnh", "Trung bình / độ lệch chuẩn điểm ảnh", "Lớp ít nhất – nhiều nhất (ảnh)", "Tám điểm ảnh giữa ảnh đầu tiên", "Nhãn (đầu ra)"],
                             [[k, " × ".join(map(str, x["shape"])), f"{vn(x['mean'], 2)} / {vn(x['std'], 2)}", f"{vn_int(min(x['counts']))} – {vn_int(max(x['counts']))}",
                               " ".join(map(str, x["row"])), x["label"]] for k, x in c3.items()])
    derma = c3["DermaMNIST"]["counts"]
    v |= {"d3.derma_ratio": vn(max(derma) / min(derma), 0), "d3.derma_major": vn_pct(max(derma) / sum(derma))}
    c4 = d["ch4"]
    num = lambda xs, nd=0: "; ".join(vn(x, nd).replace("-", "−") for x in xs)                          # noqa: E731
    t["d4.samples"] = md_table(["Bộ", "Tám giá trị liên tiếp", "Tự tương quan ở khoảng dự báo"],
                               [[f"CGMacros, người số {c4['cgm']['subject']} (mg/dL, mỗi 15 phút)", num(c4["cgm"]["sample"]), vn(c4["cgm"]["ac"], 2) + " (30 phút)"],
                                ["PM2.5 Hà Nội từ 7 giờ 01/12/2026 (µg/m³, mỗi giờ)", num(c4["pm25"]["sample"], 1), vn(c4["pm25"]["ac"], 2) + " (6 giờ)"],
                                ["FPT, tám phiên cuối (lợi suất %, mỗi ngày)", num(c4["stocks"]["sample"], 2), vn(c4["stocks"]["ac"], 2).replace("-", "−") + " (1 ngày)"]])
    g = c4["cgm"]["groups"]
    t["d4.groups"] = md_table(["Nhóm (theo A1C)", "Số người", "Đường huyết trung bình (mg/dL)", "Độ lệch chuẩn"], [[k, x["people"], vn(x["mean"], 0), vn(x["sd"], 0)] for k, x in g.items()])
    v |= {"d4.cgm_n": vn_int(c4["cgm"]["n"]), "d4.cgm_people": c4["cgm"]["people"], "d4.cgm_floor": vn_pct(c4["cgm"]["floor"]), "d4.pm_n": vn_int(c4["pm25"]["n"]), "d4.pm_mean": vn(c4["pm25"]["mean"], 0),
          "d4.pm_max": vn(c4["pm25"]["max"], 0), "d4.pm_over50": vn_pct(c4["pm25"]["over50"], 0), "d4.ret_kurt": vn(c4["stocks"]["kurt"], 0), "d4.ret_sd": vn(c4["stocks"]["sd"], 1),
          "d4.cgm_ac": vn(c4["cgm"]["ac"], 2), "d4.pm_ac": vn(c4["pm25"]["ac"], 2), "d4.ret_ac": vn(c4["stocks"]["ac"], 2).replace("-", "−")}
    pk, pb, mq = d["ch56"]["primekg"], d["ch56"]["pubmed"], d["ch56"]["medquad"]
    t["d5.samples"] = md_table(["Bộ", "Một mẫu", "Đi vào KG thành"],
                               [["PrimeKG", f"{a} ({ka}) – {r} – {b} ({kb})", f"`(:{ka})-[:{r}]->(:{kb})`"] for a, ka, r, b, kb in pk["sample"]]
                               + [["PubMed", f"PMID {pb['sample'][0]}, {pb['sample'][2]}: “{pb['sample'][3]}…”", "nút `Article`, cạnh `ABOUT`, `TAGGED_WITH`, `CITES`"],
                                  ["MedQuAD", f"“{mq['sample'][1]}” → “{mq['sample'][2]}…”", "nút `Question` và `Passage`"]])
    v |= {"d5.pk_nodes": vn_int(pk["nodes"]), "d5.pk_edges": vn_int(pk["edges"]), "d5.pk_rel": len(pk["relations"]), "d5.pk_deg": vn(pk["mean_degree"], 1), "d5.pk_med": vn(pk["median_degree"], 0),
          "d5.pk_hub": pk["hub"][0], "d5.pk_hubdeg": vn_int(pk["hub"][1]), "d5.mq_words": vn(mq["median_words"], 0), "d5.pb_n": vn_int(pb["n"]),
          "d5.pk_types": ", ".join(f"{vn_int(n)} {k}" for k, n in pk["types"].items())}
    c7 = d["ch7"]
    t["d7.sample"] = md_table(["Tuổi", "Giới", "A1C (%)", "BMI", "Trạng thái s", "Hành động π∗(s)"], c7["sample"])
    v |= {"d7.n": vn_int(c7["n"]), "d7.pre": vn_int(sum(c7["counts"][2:])), "d7.pre_pct": vn_pct(sum(c7["counts"][2:]) / c7["n"]),
          "d7.top_state": c7["states"][int(np.argmax(c7["counts"]))], "d7.top_n": vn_int(max(c7["counts"]))}
    return v, t


def main() -> None:
    import sys
    parts = {"ch1": chapter1, "ch2": chapter2, "ch3": chapter3, "ch4": chapter4, "ch56": chapter56, "ch7": chapter7}
    out = json.loads(JSON.read_text(encoding="utf-8")) if JSON.exists() else {}
    for name in sys.argv[1:] or parts:
        out[name] = parts[name]()
        print("xong", name, flush=True)
    JSON.write_text(json.dumps(out, ensure_ascii=False, indent=1, default=float), encoding="utf-8")


if __name__ == "__main__":
    main()
