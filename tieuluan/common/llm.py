"""Mô hình ngôn ngữ chạy trên máy (Qwen2.5-1.5B-Instruct), dùng chung cho Chương 5, Chương 7 và Project 01.

Nói đơn giản: đây là "người viết câu trả lời". Ta đưa cho nó câu hỏi + các đoạn tài liệu đã tìm được,
nó viết câu trả lời bằng lời. Mô hình nhỏ (1,5 tỉ tham số) nên chạy được trên CPU, mỗi câu mất vài chục giây.

Nạp ở dạng bfloat16 (2 byte/tham số, khoảng 3 GB RAM) thay vì float32 (6 GB) để máy 16 GB vẫn chạy được
cùng Neo4j. Giải mã tham lam (greedy): luôn chọn từ có xác suất cao nhất nên chạy lại cho cùng kết quả.
"""

from __future__ import annotations

import time

from common.paths import MODELS

QWEN = MODELS / "chapter05" / "llm"     # tải bằng scripts/chapter05/download_llm.py (đã có sẵn trên máy)


class LocalLLM:
    def __init__(self, path=QWEN, threads: int = 8):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        torch.set_num_threads(threads)
        t0 = time.perf_counter()
        self.torch = torch
        self.tokenizer = AutoTokenizer.from_pretrained(str(path), local_files_only=True)
        self.model = AutoModelForCausalLM.from_pretrained(str(path), local_files_only=True, dtype=torch.bfloat16,
                                                          low_cpu_mem_usage=True).eval()
        self.load_seconds = time.perf_counter() - t0
        self.name = "Qwen2.5-1.5B-Instruct (bfloat16, CPU)"

    def chat(self, system: str, user: str, max_new_tokens: int = 160) -> str:
        """Gửi một lượt hội thoại (lời dặn hệ thống + câu người dùng), trả về câu trả lời dạng chữ."""
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        prompt = self.tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        inputs = self.tokenizer(prompt, return_tensors="pt")
        with self.torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False,
                                      pad_token_id=self.tokenizer.eos_token_id)
        return self.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True).strip()
