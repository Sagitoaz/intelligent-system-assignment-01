"""Huấn luyện agent Deep Learning của project01 trên khảo sát CDC BRFSS 2025 (bản mới nhất), kiểm định thêm trên BRFSS 2024.

Nhãn 3 mức: 0 = không tiểu đường, 1 = tiền tiểu đường, 2 = tiểu đường.
Chạy: .venv\\Scripts\\python.exe project01/train/train_dl.py
Kết quả: project01/artifacts/dl_model.npz (trọng số cho suy luận bằng numpy) và dl_metrics.json.

======================================================================================================
BẢN ĐỒ FILE
======================================================================================================
Chức năng: huấn luyện agent "Bác sĩ dữ liệu" = mạng nơ-ron MLP (PyTorch) dự đoán 3 mức nguy cơ tiểu đường từ 17 chỉ số khảo sát
BRFSS 2025 của CDC. Chỉ lúc HUẤN LUYỆN mới cần torch; khi chạy demo, mas/dl_agent.py suy luận thuần numpy từ dl_model.npz.
Đọc : data/processed/brfss2025.csv (319.444 người trả lời hợp lệ; giữ các dòng đủ 17 đặc trưng) qua train/brfss.py;
      data/processed/brfss2024.csv để kiểm định theo thời gian. Hai file do data_sources/brfss.py tạo từ tệp gốc của CDC
      (https://www.cdc.gov/brfss/annual_data/annual_data.htm).
Ghi : artifacts/dl_model.npz (mean, std, trọng số w0..w3/b0..b3, n_layers, scale) và artifacts/dl_metrics.json (mọi số liệu báo cáo).
Hàm : build_model (kiến trúc), numpy_forward (suy luận numpy, phải khớp PyTorch), fit (vòng huấn luyện + chọn epoch), main (toàn bộ quy trình).
Quy trình trong main() (theo thứ tự):
  1. Chia dữ liệu 2025: 80% train / 20% test (stratify theo nhãn, seed 42); trong train lại tách 15% làm validation để chọn epoch và ngưỡng.
  2. Chuẩn hóa z-score bằng mean/std của TẬP TRAIN (không rò rỉ thông tin từ test).
  3. Baseline: Logistic Regression cân bằng lớp, để có mốc so sánh.
  4. MLP 17 -> 128 -> 64 -> 32 -> 3, ReLU, Dropout 0,15 và 0,1; loss CrossEntropy có trọng số lớp; Adam lr 2e-3; 14 epoch, batch 1024.
  5. Early stopping thủ công: giữ trọng số của epoch có AUC (one-vs-rest) validation cao nhất.
  6. Kiểm tra bản numpy cho kết quả trùng PyTorch (assert), rồi chọn decision_scale (hệ số nhân xác suất lớp "pre", "diabetes") trên validation.
  7. Đánh giá trên test: accuracy, macro-F1, AUC, recall từng lớp, ma trận nhầm lẫn, ROC từng lớp; độ quan trọng đặc trưng bằng hoán vị.
  8. Kiểm định theo thời gian: BRFSS 2024 không hỏi huyết áp cao / cholesterol cao, nên huấn luyện thêm một biến thể 15 đặc trưng
     (bỏ hai cột đó) trên cùng tập train 2025 rồi so AUC trên test 2025 và trên toàn bộ BRFSS 2024.
Hạn chế: lớp "tiền tiểu đường" hiếm nên recall thấp; mô hình không dùng xét nghiệm đường huyết nên chỉ ước lượng nguy cơ từ
lối sống và bệnh nền, không chẩn đoán. Chi tiết độ tin cậy: train/eval_trust.py.
======================================================================================================
"""
from __future__ import annotations

import json
import os
import sys
import time

import numpy as np
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score, roc_auc_score, roc_curve
from sklearn.model_selection import train_test_split

torch.set_num_threads(3)  # máy dùng chung CPU với các thí nghiệm khác

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "project01", "artifacts")
sys.path.insert(0, ROOT)
from project01.mas.data import FEATURES  # noqa: E402
from project01.train import brfss  # noqa: E402

EPOCHS, BATCH = 14, 1024
SEED = 42  # cố định hạt giống để chia dữ liệu và khởi tạo trọng số tái lập được


def build_model(n_in):
    """Kiến trúc MLP 3 lớp ẩn: n_in (17) -> 128 -> 64 -> 32 -> 3 (logit cho 3 lớp; softmax được áp dụng bên ngoài/trong CrossEntropyLoss).

    ReLU làm phi tuyến; Dropout 0,15 và 0,1 ở hai lớp đầu để giảm overfitting (không dropout ở lớp cuối cho tầng nhỏ nhất).
    """
    return torch.nn.Sequential(
        torch.nn.Linear(n_in, 128), torch.nn.ReLU(), torch.nn.Dropout(0.15),
        torch.nn.Linear(128, 64), torch.nn.ReLU(), torch.nn.Dropout(0.1),
        torch.nn.Linear(64, 32), torch.nn.ReLU(),
        torch.nn.Linear(32, 3))


def numpy_forward(params, x):
    """Suy luận thuần numpy: params = [(W, b), ...] (W đã chuyển vị), x = ma trận (N, số đặc trưng) đã chuẩn hóa. Trả xác suất softmax (N, 3).

    Giống hệt mas/dl_agent.py nên demo không cần cài torch. Dropout bị bỏ khi suy luận (đúng như model.eval()).
    """
    h = x
    for i, (w, b) in enumerate(params):
        h = h @ w + b
        if i < len(params) - 1:
            h = np.maximum(h, 0)  # ReLU cho mọi lớp trừ lớp cuối
    h = h - h.max(axis=1, keepdims=True)  # trừ max từng dòng để softmax ổn định số học (tránh tràn exp)
    e = np.exp(h)
    return e / e.sum(axis=1, keepdims=True)


def fit(Xfit, yfit, Xval, yval):
    """Huấn luyện MLP trên (Xfit, yfit), sau mỗi epoch đo AUC trên validation và giữ trọng số của epoch tốt nhất.

    Trả (model đã nạp trọng số tốt nhất, lịch sử từng epoch, epoch tốt nhất, số giây huấn luyện).
    Trọng số lớp = (N / (3 * số mẫu lớp))^0,75: lớp hiếm bị phạt nặng hơn khi đoán sai; mũ 0,75 (thay vì 1,0 = cân bằng hoàn toàn)
    để tăng recall lớp hiếm mà accuracy không sụp quá nhiều.
    """
    torch.manual_seed(SEED)
    model = build_model(Xfit.shape[1])
    weights = torch.tensor((len(yfit) / (3 * np.bincount(yfit))) ** 0.75, dtype=torch.float32)
    loss_fn = torch.nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.Adam(model.parameters(), lr=2e-3, weight_decay=1e-5)   # weight_decay = L2 nhẹ chống overfitting
    Xt, yt, Xv = torch.tensor(Xfit), torch.tensor(yfit), torch.tensor(Xval)
    history, best = [], (-1.0, None, 0)
    t0 = time.time()
    for epoch in range(EPOCHS):
        model.train()                                   # bật Dropout
        perm = torch.randperm(len(Xt))                  # xáo trộn dữ liệu mỗi epoch
        total = 0.0
        for i in range(0, len(Xt), BATCH):
            idx = perm[i:i + BATCH]
            opt.zero_grad()
            loss = loss_fn(model(Xt[idx]), yt[idx])
            loss.backward()                             # lan truyền ngược gradient
            opt.step()                                  # cập nhật trọng số bằng Adam
            total += float(loss) * len(idx)
        model.eval()                                    # tắt Dropout để đánh giá
        with torch.no_grad():
            pv = torch.softmax(model(Xv), 1).numpy()
        val_auc = float(roc_auc_score(yval, pv, multi_class="ovr"))
        history.append(dict(epoch=epoch + 1, train_loss=round(total / len(Xt), 4),
                            val_macro_f1=round(float(f1_score(yval, pv.argmax(1), average="macro")), 4), val_auc_ovr=round(val_auc, 4)))
        print(history[-1])
        if val_auc > best[0]:                           # early stopping thủ công: nhớ epoch có AUC validation cao nhất
            best = (val_auc, {k: v.clone() for k, v in model.state_dict().items()}, epoch + 1)
    model.load_state_dict(best[1])
    model.eval()
    return model, history, best[2], round(time.time() - t0, 1)


def to_numpy(model):
    """Trích trọng số các lớp Linear ra numpy (W chuyển vị để dùng h @ W + b)."""
    return [(layer.weight.detach().numpy().T.astype("float32"), layer.bias.detach().numpy().astype("float32"))
            for layer in model if isinstance(layer, torch.nn.Linear)]


def temporal_check(Xtr, ytr, Xte, yte):
    """Kiểm định theo thời gian: biến thể bỏ HighBP, HighChol (BRFSS 2024 không có hai câu này), học trên train 2025,
    đo AUC trên test 2025 và trên toàn bộ BRFSS 2024. Nếu AUC 2024 gần bằng 2025, quan hệ học được ổn định qua hai năm."""
    keep = [FEATURES.index(f) for f in brfss.TEMPORAL_FEATURES]
    X24, y24, info24 = brfss.load(2024, brfss.TEMPORAL_FEATURES)
    a, b = Xtr[:, keep], Xte[:, keep]
    mean, std = a.mean(axis=0), a.std(axis=0) + 1e-6
    Xfit, Xval, yfit, yval = train_test_split((a - mean) / std, ytr, test_size=0.15, random_state=SEED, stratify=ytr)
    model, _, best_epoch, _ = fit(Xfit, yfit, Xval, yval)
    params = to_numpy(model)
    p25 = numpy_forward(params, (b - mean) / std)
    p24 = numpy_forward(params, (X24 - mean) / std)
    auc = lambda y, p: float(roc_auc_score(y, p, multi_class="ovr"))                     # noqa: E731
    auc_dia = lambda y, p: float(roc_auc_score((y == 2).astype(int), p[:, 2]))           # noqa: E731
    return dict(features=brfss.TEMPORAL_FEATURES, best_epoch=best_epoch, data_2024=info24,
                class_counts_2024={c: int((y24 == k).sum()) for k, c in enumerate(["none", "pre", "diabetes"])},
                auc_ovr_2025_test=auc(yte, p25), auc_ovr_2024=auc(y24, p24),
                auc_diabetes_2025_test=auc_dia(yte, p25), auc_diabetes_2024=auc_dia(y24, p24))


def main():
    """Toàn bộ quy trình huấn luyện + đánh giá + lưu mô hình (xem BẢN ĐỒ FILE ở đầu file). Không có đầu vào/đầu ra trả về."""
    np.random.seed(SEED)
    X, y, info = brfss.load(2025)
    counts = np.bincount(y, minlength=3)
    print(info, "class counts", counts.tolist())
    # bước 1: chia 80/20 có phân tầng (stratify) để tỉ lệ 3 lớp ở train và test giống nhau (lớp "pre" rất hiếm)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=SEED, stratify=y)
    # bước 2: chuẩn hóa z-score; mean/std CHỈ tính trên train rồi áp cho test (tránh rò rỉ dữ liệu); +1e-6 tránh chia cho 0
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0) + 1e-6
    Xtr_n, Xte_n = (Xtr - mean) / std, (Xte - mean) / std
    # tách thêm validation (15% của train) để chọn epoch tốt nhất và decision_scale mà không "nhìn trộm" tập test
    Xfit, Xval, yfit, yval = train_test_split(Xtr_n, ytr, test_size=0.15, random_state=SEED, stratify=ytr)

    # bước 3 - baseline: hồi quy logistic cân bằng lớp, cùng dữ liệu, cùng cách chia: MLP có đáng giá hơn mô hình tuyến tính không?
    t0 = time.time()
    lr = LogisticRegression(max_iter=300, class_weight="balanced")
    lr.fit(Xtr_n, ytr)
    p_lr = lr.predict_proba(Xte_n)
    base = dict(name="Logistic Regression (cân bằng lớp)", accuracy=float(accuracy_score(yte, p_lr.argmax(1))),
                macro_f1=float(f1_score(yte, p_lr.argmax(1), average="macro")),
                auc_ovr=float(roc_auc_score(yte, p_lr, multi_class="ovr")), seconds=round(time.time() - t0, 1))
    print("baseline", base)

    # bước 4, 5 - MLP 3 lớp ẩn, giữ epoch có AUC validation cao nhất
    model, history, best_epoch, seconds = fit(Xfit, yfit, Xval, yval)
    with torch.no_grad():
        pv = torch.softmax(model(torch.tensor(Xval)), 1).numpy()
        pt = torch.softmax(model(torch.tensor(Xte_n)), 1).numpy()

    # bước 6a - bản numpy phải trùng PyTorch (sai số < 1e-4)
    params = to_numpy(model)
    probs = numpy_forward(params, Xte_n)
    assert np.allclose(probs, pt, atol=1e-4)
    # bước 6b - hệ số điều chỉnh ngưỡng quyết định (chỉ dùng để gán nhãn), chọn trên validation để cực đại macro-F1.
    # argmax thuần gần như không bao giờ đoán "pre" do lớp này quá hiếm; nhân xác suất lớp "pre" với s_pre và lớp "diabetes"
    # với s_dia rồi mới argmax sẽ cân bằng lại. Đổi lại: recall tăng nhưng cảnh báo sai cũng tăng (xem argmax_without_scale).
    best_scale, best_f1 = (1.0, 1.0), -1.0
    for s_pre in np.arange(1.0, 14.01, 0.5):
        for s_dia in np.arange(0.6, 3.01, 0.1):
            f = f1_score(yval, (pv * np.array([1.0, s_pre, s_dia])).argmax(1), average="macro")
            if f > best_f1:
                best_f1, best_scale = f, (float(s_pre), float(s_dia))
    scale = np.array([1.0, best_scale[0], best_scale[1]], dtype="float32")
    # bước 7 - đánh giá trên TEST (chỉ chạm tập test một lần ở bước này)
    pred_raw = probs.argmax(1)
    pred = (probs * scale).argmax(1)
    cm_raw = confusion_matrix(yte, pred_raw)
    raw_metrics = dict(accuracy=float(accuracy_score(yte, pred_raw)), macro_f1=float(f1_score(yte, pred_raw, average="macro")),
                       recall_per_class=(cm_raw.diagonal() / cm_raw.sum(1)).tolist())
    cm = confusion_matrix(yte, pred)
    recalls = (cm.diagonal() / cm.sum(axis=1)).tolist()
    precisions = (cm.diagonal() / np.maximum(cm.sum(axis=0), 1)).tolist()
    roc = {}  # ROC one-vs-rest cho từng lớp; thưa bớt về ~150 điểm để file JSON nhẹ
    for k, name in enumerate(["none", "pre", "diabetes"]):
        fpr, tpr, _ = roc_curve((yte == k).astype(int), probs[:, k])
        step = max(1, len(fpr) // 150)
        roc[name] = dict(fpr=[round(float(v), 4) for v in fpr[::step]], tpr=[round(float(v), 4) for v in tpr[::step]],
                         auc=round(float(roc_auc_score((yte == k).astype(int), probs[:, k])), 4))

    # độ quan trọng đặc trưng bằng hoán vị (6.000 hồ sơ test, đo giảm AUC): xáo trộn MỘT cột rồi xem AUC giảm bao nhiêu;
    # giảm càng nhiều = mô hình càng dựa vào cột đó. Lặp 3 lần lấy trung bình. Chỉ mô tả mô hình, KHÔNG suy ra nhân quả.
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(Xte_n), 6000, replace=False)
    base_auc = roc_auc_score(yte[sub], numpy_forward(params, Xte_n[sub]), multi_class="ovr")
    importance = {}
    for j, name in enumerate(FEATURES):
        drops = []
        for _ in range(3):
            xp = Xte_n[sub].copy()
            xp[:, j] = rng.permutation(xp[:, j])
            drops.append(base_auc - roc_auc_score(yte[sub], numpy_forward(params, xp), multi_class="ovr"))
        importance[name] = round(float(np.mean(drops)), 4)

    # bước 8 - kiểm định theo thời gian trên BRFSS 2024
    temporal = temporal_check(Xtr, ytr, Xte, yte)
    print("temporal", {k: v for k, v in temporal.items() if k.startswith("auc")})

    # lưu mô hình: mean/std (để chuẩn hóa hồ sơ mới), trọng số từng lớp, scale (decision_scale). mas/dl_agent.py đọc đúng các khóa này
    os.makedirs(OUT, exist_ok=True)
    flat = {"mean": mean.astype("float32"), "std": std.astype("float32"), "n_layers": np.array(len(params)), "scale": scale}
    for i, (w, b) in enumerate(params):
        flat[f"w{i}"], flat[f"b{i}"] = w, b
    np.savez(os.path.join(OUT, "dl_model.npz"), **flat)
    n_params = int(sum(w.size + b.size for w, b in params))
    metrics = dict(
        dataset="CDC BRFSS 2025", data=info, rows=int(len(y)), train_rows=int(len(Xtr)), test_rows=int(len(Xte)),
        fit_rows=int(len(yfit)), val_rows=int(len(yval)),
        class_counts={"none": int(counts[0]), "pre": int(counts[1]), "diabetes": int(counts[2])}, features=FEATURES, seed=SEED,
        architecture=f"{len(FEATURES)} -> 128 -> 64 -> 32 -> 3 (ReLU, dropout 0,15/0,1)", n_params=n_params, epochs=EPOCHS,
        batch_size=BATCH, optimizer="Adam lr=2e-3, weight_decay=1e-5", class_weight_power=0.75,
        train_seconds=seconds, accuracy=float(accuracy_score(yte, pred)), macro_f1=float(f1_score(yte, pred, average="macro")),
        auc_ovr=float(roc_auc_score(yte, probs, multi_class="ovr")), recall_per_class=recalls, precision_per_class=precisions,
        confusion_matrix=cm.tolist(), baseline=base, history=history, best_epoch=best_epoch,
        decision_scale=[float(v) for v in scale], argmax_without_scale=raw_metrics, roc=roc, importance=importance,
        importance_metric="giảm AUC one-vs-rest khi xáo trộn cột", temporal=temporal,
        feature_stats={n: dict(mean=float(m), std=float(s)) for n, m, s in zip(FEATURES, mean, std)})
    with open(os.path.join(OUT, "dl_metrics.json"), "w", encoding="utf-8") as f:
        json.dump(metrics, f, ensure_ascii=False, indent=1)
    print("MLP", {k: metrics[k] for k in ("accuracy", "macro_f1", "auc_ovr")}, "recalls", [round(r, 3) for r in recalls])


if __name__ == "__main__":
    main()
