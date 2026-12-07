"""Đóng gói mô hình ảnh đáy mắt để triển khai: xuất ONNX, đọc ảnh mới, tiền xử lý đúng như lúc huấn luyện, dự đoán.

Nói đơn giản: khi đưa mô hình ra dùng thật, ta không mang theo cả mã huấn luyện. Chỉ cần ba thứ:
(1) tệp mô hình `retina_classifier.onnx`, (2) tệp cấu hình `retina_config.json` (kích thước ảnh, trung bình và độ lệch
chuẩn để chuẩn hóa, tên lớp), (3) lớp `RetinaClassifier` dưới đây. ONNX Runtime chạy được trên máy chủ, điện thoại,
trình duyệt mà không cần PyTorch.
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch


def export_onnx(model: torch.nn.Module, size: int, path: Path) -> Path:
    """Xuất mô hình PyTorch sang ONNX, cho phép số ảnh mỗi lô thay đổi."""
    model.eval()
    example = torch.zeros(2, 3, size, size)   # lô 2 ảnh: chiều lô phải >1 để đánh dấu "thay đổi được"
    program = torch.onnx.export(model, (example,), dynamo=True, input_names=["image"], output_names=["logits"],
                                dynamic_shapes={"x": {0: torch.export.Dim("batch")}})
    program.save(str(path), external_data=False)                       # một tệp duy nhất, kèm cả trọng số
    return path


class RetinaClassifier:
    """Mô hình phân loại mức độ bệnh võng mạc tiểu đường, kèm bước tiền xử lý đã lưu."""

    def __init__(self, model_dir: Path, engine: str = "onnx", torch_model: torch.nn.Module | None = None):
        cfg = json.loads((model_dir / "retina_config.json").read_text(encoding="utf-8"))
        self.size, self.classes = cfg["size"], cfg["classes"]
        self.mean = np.array(cfg["mean"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.std = np.array(cfg["std"], dtype=np.float32).reshape(1, 3, 1, 1)
        self.engine = engine
        if engine == "onnx":
            import onnxruntime as ort
            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 3
            self.session = ort.InferenceSession(str(model_dir / "retina_classifier.onnx"), opts,
                                                providers=["CPUExecutionProvider"])
        else:
            self.model = torch_model.eval()

    def preprocess(self, images: np.ndarray) -> np.ndarray:
        """uint8 (N, 3, H, W) -> float32 đã chuẩn hóa, đúng như khi huấn luyện."""
        return ((images.astype(np.float32) / 255 - self.mean) / self.std).astype(np.float32)

    def load_image(self, path: Path) -> np.ndarray:
        """Đọc ảnh bất kỳ (PNG/JPG), đổi sang RGB, thu về size×size như dữ liệu huấn luyện."""
        from PIL import Image
        img = Image.open(path).convert("RGB")
        if img.size != (self.size, self.size):
            img = img.resize((self.size, self.size), Image.BICUBIC)
        return np.asarray(img).transpose(2, 0, 1)[None]

    def logits(self, x: np.ndarray) -> np.ndarray:
        if self.engine == "onnx":
            return self.session.run(None, {self.session.get_inputs()[0].name: x})[0]
        with torch.no_grad():
            return self.model(torch.from_numpy(x)).numpy()

    def predict_batch(self, images: np.ndarray, batch: int = 256) -> np.ndarray:
        """Xác suất các lớp cho nhiều ảnh uint8 (N, 3, H, W)."""
        z = np.concatenate([self.logits(self.preprocess(images[i:i + batch])) for i in range(0, len(images), batch)])
        z = np.exp(z - z.max(1, keepdims=True))
        return z / z.sum(1, keepdims=True)

    def predict(self, path: Path) -> dict:
        """Ảnh mới -> lớp dự đoán, tên lớp và xác suất từng lớp."""
        proba = self.predict_batch(self.load_image(path))[0]
        k = int(proba.argmax())
        return {"label": k, "class": self.classes[k], "proba": proba.round(4).tolist()}
