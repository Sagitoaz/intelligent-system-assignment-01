"""Số liệu và bảng cho docs/tieuluan/md/03_cnn.md: {{v:ch3.*}} và {{t:ch3.*}}.

Mọi giá trị đọc từ results/tieuluan/ch3_cnn/*.json (do experiments.py ghi) hoặc tính từ chính kiến trúc mạng,
nên khi chạy lại thí nghiệm, chương tự cập nhật.
"""

from __future__ import annotations

import json

import numpy as np

from common.paths import RESULTS
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

OUT = RESULTS / "tieuluan" / "ch3_cnn"

# Kết quả công bố trong bài báo MedMNIST v2 (Yang và cộng sự, Scientific Data 2023, bảng benchmark 2D): (AUC, ACC)
MEDMNIST_V2_BENCHMARK = {
    "retinamnist": {"ResNet-18 (28)": (0.717, 0.524), "ResNet-18 (224)": (0.710, 0.493), "ResNet-50 (28)": (0.726, 0.528),
                    "ResNet-50 (224)": (0.716, 0.511), "auto-sklearn": (0.690, 0.515), "AutoKeras": (0.719, 0.503),
                    "Google AutoML Vision": (0.750, 0.531)},
    "dermamnist": {"ResNet-18 (28)": (0.917, 0.735), "ResNet-18 (224)": (0.920, 0.754), "ResNet-50 (28)": (0.913, 0.735),
                   "ResNet-50 (224)": (0.912, 0.731), "auto-sklearn": (0.902, 0.719), "AutoKeras": (0.915, 0.749),
                   "Google AutoML Vision": (0.914, 0.768)},
}
MODEL_NAMES = {"vgg16": "CNN kiểu VGG (học từ đầu)", "resnet18_scratch": "ResNet-18 (học từ đầu)",
               "resnet18_imagenet": "ResNet-18 (học chuyển giao ImageNet)"}
DATASET_NAMES = {"retinamnist": "RetinaMNIST", "dermamnist": "DermaMNIST"}


def load(name: str):
    path = OUT / f"{name}.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def sci(x: float) -> str:
    """1.1e-07 -> 1,1·10⁻⁷ (dạng khoa học kiểu Việt Nam)."""
    mant, exp = f"{x:.1e}".split("e")
    sup = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")
    return f"{mant.replace('.', ',')}·10{str(int(exp)).translate(sup)}"


def pp(x: float) -> str:
    """Hiệu hai tỉ lệ, đơn vị điểm phần trăm."""
    return vn(100 * x, 1) + " điểm %"


def mean_sd(xs: list[float]) -> str:
    return vn(float(np.mean(xs))) + (f" ± {vn(float(np.std(xs, ddof=1)))}" if len(xs) > 1 else "")


def minutes(seconds: float) -> str:
    return vn(seconds / 60, 1)


# ------------------------------------------------------------------------------------- Bảng tính từ kiến trúc
def conv_out(n: int, k: int, s: int, p: int) -> int:
    return (n + 2 * p - k) // s + 1


def layer_table() -> str:
    """Kích thước tensor và số tham số từng lớp của CNN nhỏ (Fashion-MNIST)."""
    rows, c, n, total = [], 1, 28, 0
    spec = [("Conv 3×3, 8 bộ lọc, s = 1, p = 1", "conv", 8), ("ReLU", "act", None), ("MaxPool 2×2, s = 2", "pool", None),
            ("Conv 3×3, 16 bộ lọc, s = 1, p = 1", "conv", 16), ("ReLU", "act", None), ("MaxPool 2×2, s = 2", "pool", None)]
    rows.append(["Ảnh vào", "1 × 28 × 28", "–", "0"])
    for name, kind, f in spec:
        if kind == "conv":
            params = f * (c * 9) + f
            formula = f"{f} × ({c} × 3 × 3) + {f}"
            c, n = f, conv_out(n, 3, 1, 1)
        elif kind == "pool":
            params, formula, n = 0, "–", n // 2
        else:
            params, formula = 0, "–"
        total += params
        rows.append([name, f"{c} × {n} × {n}", formula, vn_int(params)])
    d = c * n * n
    rows.append(["Làm phẳng (flatten)", vn_int(d), "–", "0"])
    rows.append(["Kết nối đầy đủ 784 → 10 (+ softmax)", "10", f"{vn_int(d)} × 10 + 10", vn_int(d * 10 + 10)])
    total += d * 10 + 10
    rows.append(["**Tổng**", "", "", f"**{vn_int(total)}**"])
    return md_table(["Lớp", "Kích thước đầu ra (C × H × W)", "Cách tính số tham số", "Số tham số"], rows)


def hyper_table() -> str:
    """Ảnh hưởng của kernel, stride, padding, số bộ lọc tới kích thước đầu ra và số tham số (ảnh vào 32 × 32 × 3)."""
    cases = [(3, 1, 0, 16, "Kernel 3×3, không đệm (valid)"), (3, 1, 1, 16, "Kernel 3×3, đệm 1 (same)"),
             (5, 1, 2, 16, "Kernel 5×5, đệm 2 (same)"), (3, 2, 1, 16, "Kernel 3×3, bước 2, đệm 1"),
             (3, 1, 1, 64, "Như dòng 2 nhưng 64 bộ lọc"), (1, 1, 0, 64, "Kernel 1×1, 64 bộ lọc")]
    rows = []
    for k, s, p, f, note in cases:
        o = conv_out(32, k, s, p)
        rows.append([note, str(k), str(s), str(p), str(f), f"{o} × {o} × {f}", vn_int(f * (3 * k * k) + f),
                     vn_int(o * o * f * 3 * k * k)])
    return md_table(["Cấu hình", "k", "s", "p", "F", "Đầu ra", "Số tham số", "Phép nhân (MAC)"], rows)


# --------------------------------------------------------------------------------------------- Fashion-MNIST
def fashion_values(v: dict, t: dict) -> None:
    r = load("fashion")
    if r is None:
        return
    ti = r["three_impl"]
    v["ch3.fm.nsub"], v["ch3.fm.epochs"], v["ch3.fm.nparams"] = vn_int(ti["n_train"]), ti["epochs"], vn_int(ti["n_params"])
    v["ch3.fm.batch"] = ti["batch"]
    v["ch3.fm.gradcheck"] = sci(ti["grad_check_max_abs_diff"])
    names = {"numpy": "NumPy (tự viết, im2col)", "keras": "Keras 3 (TensorFlow)", "pytorch": "PyTorch"}
    accs = [ti[k]["test_acc"] for k in names]
    v["ch3.fm.impl_spread"] = pp(max(accs) - min(accs))
    v["ch3.fm.numpy_acc"] = vn_pct(ti["numpy"]["test_acc"])
    v["ch3.fm.numpy_sec"] = vn(float(np.median(ti["numpy"]["seconds"])), 1)
    v["ch3.fm.keras_sec"] = vn(float(np.median(ti["keras"]["seconds"])), 1)
    v["ch3.fm.torch_sec"] = vn(float(np.median(ti["pytorch"]["seconds"])), 1)
    t["ch3.three_impl"] = md_table(
        ["Cách cài đặt", "Mất mát huấn luyện (epoch cuối)", "Độ chính xác kiểm định", "Độ chính xác kiểm tra",
         "Thời gian một epoch (giây, trung vị)"],
        [[n, vn(ti[k]["train_loss"][-1]), vn_pct(ti[k]["val_acc"][-1], 2), vn_pct(ti[k]["test_acc"], 2),
          vn(float(np.median(ti[k]["seconds"])), 1)] for k, n in names.items()])

    cm = {k: x for k, x in r["cnn_vs_mlp"].items() if k != "normalizer"}
    rows = []
    for name, x in cm.items():
        h = x["history"]
        rows.append([name, vn_int(x["n_params"]), vn_pct(h["train_acc"][h["best_epoch"] - 1]), vn_pct(x["test"]["acc"], 2),
                     vn_pct(x["shift_acc"]["2"]), vn_pct(x["shift_acc"]["4"]), vn(h["train_seconds"] / h["epochs_run"], 0)])
    t["ch3.cnn_vs_mlp"] = md_table(["Mô hình", "Số tham số", "Độ chính xác huấn luyện", "Độ chính xác kiểm tra",
                                    "Kiểm tra, ảnh dịch 2 điểm ảnh", "Kiểm tra, ảnh dịch 4 điểm ảnh", "Giây/epoch"], rows)
    small, mid = cm["CNN nhỏ (8–16 bộ lọc)"], cm["CNN vừa (32–64 bộ lọc)"]
    mlp1, mlp2 = cm["MLP 784–128–10"], cm["MLP 784–512–256–10"]
    v["ch3.fm.epochs_full"] = small["history"]["epochs_run"]
    v["ch3.fm.ntrain"] = vn_int(r["sizes"]["train"])
    for key, x in (("small", small), ("mid", mid), ("mlp1", mlp1), ("mlp2", mlp2)):
        v[f"ch3.fm.{key}_acc"] = vn_pct(x["test"]["acc"], 2)
        v[f"ch3.fm.{key}_params"] = vn_int(x["n_params"])
        v[f"ch3.fm.{key}_shift2"] = vn_pct(x["shift_acc"]["2"])
        v[f"ch3.fm.{key}_shift4"] = vn_pct(x["shift_acc"]["4"])
        v[f"ch3.fm.{key}_drop2"] = pp(x["shift_acc"]["0"] - x["shift_acc"]["2"])
    v["ch3.fm.ratio_mlp2_small"] = vn(mlp2["n_params"] / small["n_params"], 0)
    v["ch3.fm.ratio_mlp2_mid"] = vn(mlp2["n_params"] / mid["n_params"], 1)


# ------------------------------------------------------------------------------------------------- CIFAR-10
def cifar_values(v: dict, t: dict) -> None:
    r = load("cifar")
    if r is None or not r.get("runs"):
        return
    from tieuluan.ch3_cnn.data import CIFAR_CLASSES
    runs = r["runs"]
    v["ch3.cifar.epochs"], v["ch3.cifar.ntrain"] = r["epochs"], vn_int(r["sizes"]["train"])
    rows = []
    for name, x in runs.items():
        h = x["history"]
        b = h["best_epoch"] - 1
        rows.append([name, vn_int(x["n_params"]), str(h["best_epoch"]), vn_pct(h["train_acc"][b]), vn_pct(h["val_acc"][b]),
                     vn_pct(x["test"]["acc"], 2), vn(x["test"]["auc"]), minutes(h["train_seconds"])])
        tag = name[0]
        v[f"ch3.cifar.{tag}.test"] = vn_pct(x["test"]["acc"], 1)
        v[f"ch3.cifar.{tag}.train"] = vn_pct(h["train_acc"][b], 1)
        v[f"ch3.cifar.{tag}.gap"] = pp(h["train_acc"][b] - h["val_acc"][b])
        v[f"ch3.cifar.{tag}.params"] = vn_int(x["n_params"])
        v[f"ch3.cifar.{tag}.min"] = minutes(h["train_seconds"])
    t["ch3.cifar"] = md_table(["Cấu hình", "Số tham số", "Epoch tốt nhất", "ĐCX huấn luyện", "ĐCX kiểm định",
                               "ĐCX kiểm tra", "AUC kiểm tra", "Phút huấn luyện"], rows)
    best = max(runs, key=lambda k: runs[k]["test"]["acc"])
    v["ch3.cifar.best_name"], v["ch3.cifar.best_acc"] = best, vn_pct(runs[best]["test"]["acc"], 1)
    v["ch3.cifar.total_min"] = vn(sum(x["history"]["train_seconds"] for x in runs.values()) / 60, 0)
    cm = np.array(runs[best]["test"]["confusion"])
    per = cm.diagonal() / cm.sum(1)
    order = np.argsort(per)
    v["ch3.cifar.worst"] = f"{CIFAR_CLASSES[order[0]]} ({vn_pct(per[order[0]])}), {CIFAR_CLASSES[order[1]]} ({vn_pct(per[order[1]])})"
    v["ch3.cifar.best_classes"] = (f"{CIFAR_CLASSES[order[-1]]} ({vn_pct(per[order[-1]])}), "
                                   f"{CIFAR_CLASSES[order[-2]]} ({vn_pct(per[order[-2]])})")
    v["ch3.cifar.discussion"] = cifar_discussion(runs)
    off = cm.copy()
    np.fill_diagonal(off, 0)
    i, j = np.unravel_index(off.argmax(), off.shape)
    v["ch3.cifar.top_confusion"] = f"{off[i, j]} ảnh {CIFAR_CLASSES[i]} bị đoán là {CIFAR_CLASSES[j]}"
    v["ch3.cifar.cat_dog"] = f"{cm[3, 5]} ảnh mèo bị đoán là chó và {cm[5, 3]} ảnh chó bị đoán là mèo"


def cifar_discussion(runs: dict) -> str:
    """Đoạn nhận xét Bảng 3.10, viết theo đúng chiều của số liệu (tăng hay giảm)."""
    def get(tag):
        name = next(k for k in runs if k.startswith(tag))
        h = runs[name]["history"]
        b = h["best_epoch"] - 1
        return {"test": runs[name]["test"]["acc"], "train": h["train_acc"][b], "val": h["val_acc"][b],
                "gap": h["train_acc"][b] - h["val_acc"][b], "params": runs[name]["n_params"]}

    if not all(any(k.startswith(t) for k in runs) for t in "ABCD"):
        return "Kết quả đầy đủ bốn cấu hình ở Bảng 3.10."
    a, b, c, d = (get(t) for t in "ABCD")
    word = lambda x: "tăng" if x > 0 else "giảm"                                     # noqa: E731
    text = (f"Mạng nông A có nhiều tham số nhất ({vn_int(a['params'])}, phần lớn ở lớp kết nối đầy đủ) nhưng độ chính xác "
            f"kiểm tra chỉ {vn_pct(a['test'])}, và độ chính xác huấn luyện vượt kiểm định {pp(a['gap'])}: thiếu chuẩn hóa và "
            f"điều chuẩn, mạng bắt đầu ghi nhớ tập huấn luyện. Mạng kiểu VGG B, có số lớp tích chập gấp ba nhưng ít tham số hơn "
            f"{vn(a['params'] / b['params'], 1)} lần nhờ gộp trung bình toàn cục, {word(b['test'] - a['test'])} độ chính xác "
            f"kiểm tra lên {vn_pct(b['test'])} ({'+' if b['test'] > a['test'] else ''}{pp(b['test'] - a['test'])}). ")
    text += (f"Thêm tăng cường dữ liệu (C) làm độ chính xác huấn luyện thấp đi (bài toán huấn luyện khó hơn) nhưng "
             f"khoảng cách huấn luyện – kiểm định thu hẹp từ {pp(b['gap'])} xuống {pp(c['gap'])}, và độ chính xác kiểm tra "
             f"{word(c['test'] - b['test'])} còn {vn_pct(c['test'])}" if c["test"] < b["test"] else
             f"Thêm tăng cường dữ liệu (C) làm độ chính xác huấn luyện thấp đi (bài toán huấn luyện khó hơn) nhưng khoảng "
             f"cách huấn luyện – kiểm định thu hẹp từ {pp(b['gap'])} xuống {pp(c['gap'])}, và độ chính xác kiểm tra tăng lên "
             f"{vn_pct(c['test'])}")
    text += (". Với số epoch ít, tăng cường dữ liệu chủ yếu phát huy tác dụng chống quá khớp; khi huấn luyện dài hơn, "
             "mạng không tăng cường sẽ quá khớp ngày càng nặng còn mạng có tăng cường tiếp tục cải thiện. ")
    text += (f"ResNet-8 (D), với {vn_int(d['params'])} tham số, đạt {vn_pct(d['test'])}, "
             + ("cao nhất trong bốn cấu hình: đường tắt giúp mạng sâu hơn học nhanh và ổn định." if d["test"] >= max(a["test"], b["test"], c["test"])
                else f"{'cao hơn' if d['test'] > c['test'] else 'thấp hơn'} cấu hình C cùng tăng cường dữ liệu; ở độ sâu chỉ 8 lớp, "
                     "lợi thế của khối dư chưa thể hiện rõ như ở các mạng hàng chục lớp."))
    return text


# -------------------------------------------------------------------------------------------------- MedMNIST
def best_med(med: dict, flag: str) -> str:
    """Cấu hình có AUC kiểm tra trung bình cao nhất của một bộ dữ liệu."""
    keys = [k for k in med if k.startswith(flag + "|")]
    return max(keys, key=lambda k: np.mean([r["test"]["auc"] for r in med[k]["runs"]]))


def med_values(v: dict, t: dict) -> None:
    med = load("medmnist")
    if med is None:
        return
    rows = []
    for key, x in med.items():
        aucs = [r["test"]["auc"] for r in x["runs"]]
        accs = [r["test"]["acc"] for r in x["runs"]]
        secs = np.mean([r["history"]["train_seconds"] for r in x["runs"]])
        rows.append([DATASET_NAMES[x["dataset"]], f"{x['size']}×{x['size']}", MODEL_NAMES[x["model"]], vn_int(x["n_params"]),
                     str(len(x["runs"])), mean_sd(accs), mean_sd(aucs), minutes(secs)])
        tag = f"ch3.med.{x['dataset'][:5]}{x['size']}.{x['model']}"
        v[tag + ".auc"], v[tag + ".acc"] = vn(float(np.mean(aucs))), vn(float(np.mean(accs)))
        v[tag + ".auc_max"] = vn(max(aucs))
        v[tag + ".min"] = minutes(secs)
    t["ch3.med"] = md_table(["Bộ dữ liệu", "Ảnh", "Mô hình", "Số tham số", "Số lần chạy", "ACC kiểm tra (TB ± ĐLC)",
                             "AUC kiểm tra (TB ± ĐLC)", "Phút/lần chạy"], rows)
    bench = []
    for flag, methods in MEDMNIST_V2_BENCHMARK.items():
        for m, (auc, acc) in methods.items():
            bench.append([DATASET_NAMES[flag], m, vn(auc), vn(acc)])
    t["ch3.med_bench"] = md_table(["Bộ dữ liệu", "Phương pháp (kích thước ảnh)", "AUC", "ACC"], bench)
    retina = next(x for x in med.values() if x["dataset"] == "retinamnist")
    v["ch3.med.retina_sizes"] = " / ".join(vn_int(retina["sizes"][k]) for k in ("train", "val", "test"))
    v["ch3.med.retina_counts"] = ", ".join(f"mức {i}: {c}" for i, c in enumerate(retina["train_counts"]))
    v["ch3.med.retina_major"] = vn_pct(retina["test_counts"][0] / sum(retina["test_counts"]))
    derma = next((x for x in med.values() if x["dataset"] == "dermamnist"), None)
    if derma:
        v["ch3.med.derma_sizes"] = " / ".join(vn_int(derma["sizes"][k]) for k in ("train", "val", "test"))
        v["ch3.med.derma_major"] = vn_pct(max(derma["test_counts"]) / sum(derma["test_counts"]))
    best = best_med(med, "retinamnist")
    acc = float(np.mean([r["test"]["acc"] for r in med[best]["runs"]]))
    v["ch3.med.acc_se"] = vn(float(np.sqrt(acc * (1 - acc) / sum(retina["test_counts"]))), 3)
    v["ch3.med.discussion"] = med_discussion(med, load("pipeline"))


def med_discussion(med: dict, pipe: dict | None) -> str:
    """Nhận xét Bảng 3.11–3.12: đối chiếu với benchmark, tác dụng của học chuyển giao, phân tích lỗi trên RetinaMNIST."""
    def stats(key):
        x = med[key]
        return (float(np.mean([r["test"]["auc"] for r in x["runs"]])), float(np.mean([r["test"]["acc"] for r in x["runs"]])),
                float(np.std([r["test"]["auc"] for r in x["runs"]], ddof=1)) if len(x["runs"]) > 1 else 0.0)

    bench = MEDMNIST_V2_BENCHMARK["retinamnist"]
    b_auc = [a for a, _ in bench.values()]
    b_acc = [c for _, c in bench.values()]
    keys = [k for k in med if k.startswith("retinamnist|")]
    aucs = {k: stats(k) for k in keys}
    best = max(keys, key=lambda k: aucs[k][0])
    tl, vgg28 = "retinamnist|64|resnet18_imagenet", "retinamnist|28|vgg16"
    scratch = "retinamnist|64|resnet18_scratch"
    text = (f"**RetinaMNIST.** Các mô hình của chương đạt AUC từ {vn(min(a for a, _, _ in aucs.values()))} đến "
            f"{vn(max(a for a, _, _ in aucs.values()))} và ACC từ {vn(min(c for _, c, _ in aucs.values()))} đến "
            f"{vn(max(c for _, c, _ in aucs.values()))}, nằm trong hoặc trên khoảng của bảng tham chiếu (AUC "
            f"{vn(min(b_auc))}–{vn(max(b_auc))}, ACC {vn(min(b_acc))}–{vn(max(b_acc))}). Cao nhất là "
            f"{MODEL_NAMES[med[best]['model']]} với AUC trung bình {vn(aucs[best][0])}. ")
    if tl in aucs and vgg28 in aucs:
        text += (f"Đáng chú ý, CNN kiểu VGG chỉ {vn_int(med[vgg28]['n_params'])} tham số trên ảnh 28 × 28 đã đạt AUC "
                 f"{vn(aucs[vgg28][0])}, ngang ResNet-18 trong bài báo; học chuyển giao ({vn(aucs[tl][0])} ± {vn(aucs[tl][2])}) "
                 f"nhỉnh hơn ResNet-18 học từ đầu ({vn(aucs[scratch][0]) if scratch in aucs else '–'}) nhưng chênh lệch xấp xỉ "
                 "độ lệch chuẩn giữa các seed, nên chưa thể kết luận chắc chắn trên 400 ảnh kiểm tra. ")
    text += (f"Kết quả tuyệt đối khiêm tốn (ACC quanh 0,5) phản ánh độ khó vốn có của bài toán: chỉ "
             f"{vn_int(med[best]['sizes']['train'])} ảnh huấn luyện, "
             "nhãn thứ bậc 5 mức mà các mức kề nhau khác biệt rất tinh tế, và ảnh đã bị thu nhỏ làm mất vi phình mạch, "
             "xuất huyết nhỏ. ")
    if pipe is not None:
        cm = np.array(pipe["torch_test"]["confusion"])
        near = (np.abs(np.subtract.outer(range(5), range(5))) <= 1).astype(float).ravel() @ cm.ravel() / cm.sum()
        text += (f"Ma trận nhầm lẫn (Hình 3.14) cho thấy lỗi phần lớn là lệch một mức: tỉ lệ dự đoán đúng hoặc lệch tối đa "
                 f"một mức là {vn_pct(near)}. Mức 0 được nhận đúng {vn_pct(cm[0, 0] / cm[0].sum())}, trong khi mức 4 (tăng "
                 f"sinh, chỉ {int(cm[4].sum())} ảnh kiểm tra) chỉ nhận đúng {vn_pct(cm[4, 4] / cm[4].sum())}: lớp hiếm bị lấn át "
                 "bởi lớp đông, đúng điều bất lợi nhất về mặt lâm sàng vì đây là mức nặng cần chuyển tuyến. Trong ứng dụng lâm sàng, "
                 "nên dùng hàm mất mát có trọng số theo lớp hoặc hạ ngưỡng cho các mức nặng để ưu tiên độ nhạy. ")
    derma = [k for k in med if k.startswith("dermamnist|")]
    if derma:
        db = MEDMNIST_V2_BENCHMARK["dermamnist"]
        s = {k: stats(k) for k in derma}
        text += (f"\n\n**DermaMNIST.** " + "; ".join(f"{MODEL_NAMES[med[k]['model']]} trên ảnh {med[k]['size']} × {med[k]['size']} "
                                                     f"đạt AUC {vn(s[k][0])}, ACC {vn(s[k][1])}" for k in derma)
                 + f" (tham chiếu: AUC {vn(min(a for a, _ in db.values()))}–{vn(max(a for a, _ in db.values()))}, "
                 f"ACC {vn(min(c for _, c in db.values()))}–{vn(max(c for _, c in db.values()))}). ")
        tlk, sck = "dermamnist|64|resnet18_imagenet", "dermamnist|28|vgg16"
        if tlk in s and sck in s:
            better = s[tlk][1] > s[sck][1]
            text += (f"Với {vn_int(med[tlk]['sizes']['train'])} ảnh huấn luyện và 7 lớp, học chuyển giao từ ImageNet "
                     + (f"cho ACC cao hơn mạng nhỏ học từ đầu {pp(s[tlk][1] - s[sck][1])}: đặc trưng màu, vân, đường biên học "
                        "từ ảnh tự nhiên dùng lại được cho ảnh soi da." if better else
                        "không vượt mạng nhỏ học từ đầu trong ngân sách 10 epoch.")
                     + " Lưu ý ACC ở đây phải đặt cạnh tỉ lệ lớp đông nhất (nốt ruồi sắc tố) trên tập kiểm tra; AUC phản ánh "
                     "khả năng xếp hạng trên mọi lớp nên là thước đo chính.")
    return text


# ---------------------------------------------------------------------------------------- Quy trình ứng dụng
def pipeline_values(v: dict, t: dict) -> None:
    p = load("pipeline")
    if p is None:
        return
    from tieuluan.ch3_cnn.data import RETINA_CLASSES
    h = p["history"]
    v["ch3.pipe.seed"], v["ch3.pipe.best_epoch"], v["ch3.pipe.epochs_run"] = p["seed"], h["best_epoch"], h["epochs_run"]
    v["ch3.pipe.stopped"] = ("dừng sớm ở epoch " + str(h["stopped_early_at"])) if "stopped_early_at" in h \
        else f"chạy hết {h['epochs_run']} epoch"
    v["ch3.pipe.train_min"] = minutes(h["train_seconds"])
    v["ch3.pipe.val_auc"] = vn(max(h["val_auc"]))
    v["ch3.pipe.torch_acc"], v["ch3.pipe.torch_auc"] = vn(p["torch_test"]["acc"]), vn(p["torch_test"]["auc"])
    v["ch3.pipe.onnx_acc"], v["ch3.pipe.onnx_auc"] = vn(p["onnx_test"]["acc"]), vn(p["onnx_test"]["auc"])
    v["ch3.pipe.diff"] = sci(max(p["max_abs_diff_proba"], 1e-9))
    v["ch3.pipe.onnx_mb"], v["ch3.pipe.pt_mb"] = vn(p["onnx_mb"], 1), vn(p["pt_mb"], 1)
    v["ch3.pipe.ms_onnx"], v["ch3.pipe.ms_torch"] = vn(p["onnx"]["ms_median"], 1), vn(p["pytorch"]["ms_median"], 1)
    v["ch3.pipe.p95_onnx"] = vn(p["onnx"]["ms_p95"], 1)
    v["ch3.pipe.true"] = RETINA_CLASSES[p["true_label"]]
    v["ch3.pipe.pred"] = p["onnx"]["class"]
    v["ch3.pipe.pred_p"] = vn_pct(max(p["onnx"]["proba"]))
    v["ch3.pipe.proba"] = "; ".join(f"mức {i}: {vn(x, 2)}" for i, x in enumerate(p["onnx"]["proba"]))


def total_training_minutes() -> float:
    """Tổng thời gian huấn luyện của mọi thí nghiệm trong chương (giây đo trong lịch sử huấn luyện)."""
    s = 0.0
    if (r := load("fashion")):
        s += sum(sum(r["three_impl"][k]["seconds"]) for k in ("numpy", "keras", "pytorch"))
        s += sum(x["history"]["train_seconds"] for k, x in r["cnn_vs_mlp"].items() if k != "normalizer")
    if (r := load("cifar")):
        s += sum(x["history"]["train_seconds"] for x in r["runs"].values())
    if (r := load("medmnist")):
        s += sum(run["history"]["train_seconds"] for x in r.values() for run in x["runs"])
    if (r := load("pipeline")):
        s += r["history"]["train_seconds"]
    return s / 60


def datasets_table() -> str:
    rows = []
    if (r := load("fashion")):
        s = r["sizes"]
        rows.append(["Fashion-MNIST [@xiao2017fashion]", "ảnh xám 28×28", "10 loại quần áo, giày, túi",
                     " / ".join(vn_int(s[k]) for k in ("train", "val", "test")), "Minh họa tích chập; NumPy – Keras – PyTorch; CNN so với MLP"])
    if (r := load("cifar")):
        s = r["sizes"]
        rows.append(["CIFAR-10 [@krizhevsky2009cifar]", "ảnh màu 32×32", "10 lớp vật thể",
                     " / ".join(vn_int(s[k]) for k in ("train", "val", "test")), "So sánh kiến trúc; trực quan hóa đặc trưng; Grad-CAM"])
    if (med := load("medmnist")):
        for flag, desc, role in (("retinamnist", "5 mức bệnh võng mạc tiểu đường", "Ứng dụng y tế; học chuyển giao; quy trình triển khai"),
                                 ("dermamnist", "7 loại tổn thương da", "Ứng dụng y tế; học chuyển giao")):
            x = next((x for x in med.values() if x["dataset"] == flag), None)
            if x:
                rows.append([f"{DATASET_NAMES[flag]} (MedMNIST v2) [@yang2023medmnist]", "ảnh màu 28×28 và 64×64", desc,
                             " / ".join(vn_int(x["sizes"][k]) for k in ("train", "val", "test")), role])
    return md_table(["Bộ dữ liệu", "Dạng ảnh", "Số lớp", "Train / val / test", "Vai trò trong chương"], rows)


def values() -> tuple[dict, dict]:
    v, t = {}, {"ch3.layers": layer_table(), "ch3.hyper": hyper_table(), "ch3.datasets": datasets_table()}
    fashion_values(v, t)
    cifar_values(v, t)
    med_values(v, t)
    pipeline_values(v, t)
    v["ch3.total_min"] = vn(total_training_minutes(), 0)
    return v, t
