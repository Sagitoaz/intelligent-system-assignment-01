"""Phòng xét nghiệm: LSTM dự báo đường huyết sau 30 phút và CNN xem ảnh đáy mắt (tab "Phòng xét nghiệm").

Nói đơn giản: hai "máy" dùng lại đúng hai mô hình đã huấn luyện và đánh giá trong tiểu luận, không huấn luyện lại.
  - Máy đường huyết: LSTM 6 lớp tự viết bằng NumPy (Chương 4). Vào: 8 số đo cách nhau 15 phút. Ra: đường huyết sau 30 phút.
  - Máy soi đáy mắt: ResNet-18 học chuyển giao (Chương 3). Vào: ảnh 64×64. Ra: mức bệnh võng mạc 0–4 và vùng ảnh quan trọng (Grad-CAM).
Kết quả chỉ để xem tham khảo; buổi hội chẩn (orchestrator.py) không dùng, vì hồ sơ khám không có ảnh hay chuỗi đo liên tục.

Giao diện: static/lab.js + lab.css. Được gọi từ server.py qua routes():
    GET  /api/lab/status           mô hình đã có trên máy chưa, sai số trên tập kiểm tra
    POST /api/lab/glucose          {values: 8 số} -> dự báo + lời nhắc
    POST /api/lab/glucose/sample   {seed} -> một đoạn đo THẬT của tập kiểm tra, kèm giá trị thật sau 30 phút để đối chiếu
    POST /api/lab/eyes             {seed} -> 12 ảnh của tập kiểm tra
    POST /api/lab/eye              {index} hoặc {image, masked} -> mức bệnh, xác suất, Grad-CAM, lời khuyên
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache

import numpy as np

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
LSTM_FILE = os.path.join(ROOT, "models", "tieuluan", "ch4_rnn", "deep_cgm_numpy.npz")
CNN_FILE = os.path.join(ROOT, "models", "tieuluan", "ch3_cnn", "large", "retina_classifier.pt")
LOW, HIGH = 70, 180   # vùng mục tiêu (mg/dL), cùng ngưỡng với rules.py và "Sống 24 giờ"
MARGIN = 12           # sai số RMSE của LSTM trên tập kiểm tra, làm tròn
_LOCK = threading.Lock()

# Lời khuyên theo mức bệnh võng mạc. Từ mức 2 trở lên là nhóm cần bác sĩ mắt khám sớm (referable retinopathy).
EYE_ADVICE = [
    "Mạng không thấy dấu hiệu bệnh võng mạc. Người tiểu đường vẫn nên khám mắt định kỳ mỗi năm.",
    "Mạng nghi có dấu hiệu nhẹ. Nên khám mắt định kỳ và giữ đường huyết, huyết áp ổn định.",
    "Mạng nghi bệnh ở mức trung bình. Nên hẹn bác sĩ mắt khám sớm.",
    "Mạng nghi bệnh ở mức nặng. Nên đi khám bác sĩ mắt sớm nhất có thể.",
    "Mạng nghi bệnh ở giai đoạn tăng sinh, có thể đe dọa thị lực. Cần bác sĩ mắt khám ngay.",
]


def _chapter(name: str):
    """Nạp lười phần mô hình của tiểu luận (kéo theo torch), để máy chủ khởi động nhanh và vẫn chạy khi thiếu mô hình."""
    path = {"ch3": CNN_FILE, "ch4": LSTM_FILE}[name]
    if not os.path.isfile(path):
        raise RuntimeError(f"Máy này chưa có mô hình {os.path.relpath(path, ROOT)}. Hãy huấn luyện theo hướng dẫn trong RUN.md.")
    os.environ.setdefault("USE_TF", "0")
    with _LOCK:
        if name == "ch3":
            from tieuluan.demo import ch3 as module
            module.load("retina")
        else:
            from tieuluan.demo import ch4 as module
            module.series("cgm")
    return module


# ------------------------------------------------------------------------------------------------ LSTM đường huyết
def glucose_note(pred: float, last: float) -> dict:
    """Đổi con số dự báo thành mức cảnh báo và câu nhắc dễ hiểu."""
    if pred < LOW:
        level, text = "danger", "Có thể sắp hạ đường huyết. Hãy đo lại ngay; nếu dưới 70 mg/dL thì xử trí hạ đường huyết."
    elif pred < LOW + MARGIN and pred < last:
        level, text = "warn", f"Sát ngưỡng thấp. Mạng thường lệch khoảng {MARGIN} mg/dL, nên đường huyết vẫn có thể xuống dưới 70. Hãy đo lại sớm."
    elif pred > HIGH:
        level, text = "warn", "Đường huyết có thể cao hơn vùng mục tiêu. Hãy theo dõi thêm và đo lại."
    else:
        level, text = "ok", "Dự báo vẫn nằm trong vùng mục tiêu 70–180 mg/dL."
    diff = pred - last
    trend = "gần như không đổi" if abs(diff) < 5 else f"{'tăng' if diff > 0 else 'giảm'} khoảng {abs(diff):.0f} mg/dL"
    return dict(level=level, text=text, trend=trend)


def glucose(body: dict) -> dict:
    out = _chapter("ch4").glucose(body)
    return {**out, **glucose_note(out["pred"], out["last"])}


def glucose_sample(body: dict) -> dict:
    """Một đoạn đo thật lấy NGẪU NHIÊN từ tập kiểm tra (người mà mạng chưa gặp khi học), không chọn ca đẹp."""
    d, net, _ = _chapter("ch4").series("cgm")
    test = d["test"]
    i = int(np.random.default_rng(int(body.get("seed", 0))).integers(len(test["X"])))
    values = test["X"][i, :, 0].astype(float) * d["sd"] + d["mu"]
    pred = float(test["last"][i] + net.forward(test["X"][i:i + 1].astype(np.float64))[0] * d["sd"])
    truth, last = float(test["y_raw"][i]), float(values[-1])
    return {"values": values.round(1).tolist(), "pred": pred, "last": last, "truth": truth, "error": abs(pred - truth),
            "naive_error": abs(last - truth), "n_test": len(test["X"]), "unusual": False, **glucose_note(pred, last)}


# ------------------------------------------------------------------------------------------------ CNN đáy mắt
def _look(images: np.ndarray) -> np.ndarray:
    """Mô tả thô của ảnh: màu trung bình, độ lệch màu, độ sáng bốn góc và độ sáng ở giữa. Ảnh đáy mắt rất giống nhau ở các đặc điểm này."""
    x = images.astype(np.float32) / 255
    k = x.shape[-1] // 8
    corner = np.stack([x[..., :k, :k], x[..., :k, -k:], x[..., -k:, :k], x[..., -k:, -k:]]).mean(axis=(0, 2, 3, 4))
    middle = x[..., 2 * k:-2 * k, 2 * k:-2 * k].mean(axis=(2, 3))
    return np.column_stack([x.mean(axis=(2, 3)), x.std(axis=(2, 3)), corner, middle])


@lru_cache(maxsize=1)
def _fundus_reference():
    """Trung bình, nghịch đảo hiệp phương sai và ngưỡng (99,5% ảnh HUẤN LUYỆN nằm dưới) để nhận ra ảnh không phải đáy mắt."""
    from tieuluan.ch3_cnn import data as D
    with np.load(D.MEDMNIST_DIR / "retinamnist_64.npz") as z:
        f = _look(z["train_images"].transpose(0, 3, 1, 2))
    mu, inv = f.mean(axis=0), np.linalg.inv(np.cov(f.T) + 1e-6 * np.eye(f.shape[1]))
    dist = np.einsum("ij,jk,ik->i", f - mu, inv, f - mu)
    return mu, inv, float(np.quantile(dist, .995))


def looks_like_fundus(image: np.ndarray) -> bool:
    """image: (3, cao, rộng) uint8. Mạng CNN luôn chọn một mức bệnh kể cả với ảnh con mèo, nên phải kiểm tra riêng."""
    mu, inv, limit = _fundus_reference()
    v = _look(image[None])[0] - mu
    return bool(v @ inv @ v <= limit)


def eyes(body: dict) -> dict:
    return _chapter("ch3").samples({"dataset": "retina", "seed": int(body.get("seed", 0))})


def eye(body: dict) -> dict:
    ch3 = _chapter("ch3")
    ask = {"dataset": "retina"}
    ask.update({"image": body["image"]} if body.get("image") else {"index": body["index"]})
    out = ch3.predict(ask)
    grade = int(np.argmax([p["p"] for p in out["proba"]]))
    warning = None
    if body.get("image") and not body.get("masked") and not looks_like_fundus(ch3.uploaded(body["image"], 3, 64)):
        warning = "Ảnh này không giống ảnh đáy mắt mà mạng đã học, nên kết quả bên dưới không có ý nghĩa."
    return {**out, "grade": grade, "see_doctor": grade >= 2, "advice": EYE_ADVICE[grade], "warning": warning}


# ------------------------------------------------------------------------------------------------ Tình trạng và số liệu đánh giá
def status() -> dict:
    """Số liệu đọc từ kết quả đã lưu của tiểu luận (toàn bộ tập kiểm tra), không tính lại."""
    out: dict = {"lstm": os.path.isfile(LSTM_FILE), "cnn": os.path.isfile(CNN_FILE)}
    folder = os.path.join(ROOT, "results", "tieuluan")
    try:
        with open(os.path.join(folder, "ch4_rnn", "deep_cgm.json"), encoding="utf-8") as f:
            d = json.load(f)
        run = d["runs"]["NumPy (tự viết)"]
        # skill = 1 − (RMSE mô hình / RMSE giữ nguyên)², nên suy ngược được sai số của cách đoán "giữ nguyên"
        out["glucose"] = dict(rmse=run["rmse"], naive=run["rmse"] / (1 - run["skill"]) ** .5, n_test=d["n"]["test"])
        with open(os.path.join(folder, "ch3_cnn", "pipeline.json"), encoding="utf-8") as f:
            t = json.load(f)["torch_test"]
        c = np.array(t["confusion"])      # hàng = mức thật, cột = mức mạng đoán
        out["eye"] = dict(accuracy=t["acc"], n_test=int(c.sum()), referable_accuracy=float((c[:2, :2].sum() + c[2:, 2:].sum()) / c.sum()),
                          referable_recall=float(c[2:, 2:].sum() / c[2:].sum()), referable=int(c[2:].sum()))
    except FileNotFoundError:
        pass
    return out


def routes(clinic, speaker):
    """Hook cho server.py: (bảng GET, bảng POST)."""
    def warm() -> None:
        for name in ("ch4", "ch3"):
            try:
                _chapter(name)
            except Exception as exc:  # thiếu mô hình hoặc dữ liệu: tab báo lỗi khi dùng, các tab khác vẫn chạy
                print(f"Phòng xét nghiệm: chưa nạp được {name} ({exc})", flush=True)

    threading.Thread(target=warm, daemon=True).start()
    return {"/api/lab/status": status}, {"/api/lab/glucose": glucose, "/api/lab/glucose/sample": glucose_sample, "/api/lab/eyes": eyes, "/api/lab/eye": eye}
