"""Dịch sẵn toàn bộ kho tài liệu sang tiếng Việt và ghi project01/artifacts/translations_vi.json.

Chạy:  python -m project01.train.build_translations             dịch các mảnh còn thiếu (chạy lại thì tiếp tục, không dịch lại từ đầu)
       python -m project01.train.build_translations --download  tải VietAI/envit5-translation (1,1 GB) và nén int8 vào models/project01/envit5_ct2

Tên triệu chứng và thuật ngữ ngắn được dịch TAY trong artifacts/translations_manual.json: máy dịch sai nhiều khi không có ngữ cảnh
(ví dụ "Bradycardia", nhịp tim chậm, bị dịch thành "nhịp tim nhanh").
Các mảnh máy dịch không qua được kiểm tra con số và thuật ngữ được ghi vào khóa "failed"; cần bổ sung bản dịch tay vào tệp trên rồi chạy lại.
"""
from __future__ import annotations

import argparse
import json
import os
import shutil
import time

from project01.mas import translate as T
from project01.mas.drugs import DrugKB
from project01.mas.kb import load_rows

MANUAL = os.path.join(T.ROOT, "project01", "artifacts", "translations_manual.json")


def download() -> None:
    from ctranslate2.converters import TransformersConverter
    from huggingface_hub import snapshot_download
    raw = T.MODEL + "_tai"
    snapshot_download(T.NAME, allow_patterns=["config.json", "pytorch_model.bin", "special_tokens_map.json", "spiece.model", "token*"], local_dir=raw)
    TransformersConverter(raw, low_cpu_mem_usage=True).convert(T.MODEL, quantization="int8", force=True)
    shutil.copy(os.path.join(raw, "tokenizer.json"), T.MODEL)
    shutil.rmtree(raw)


def wanted() -> list[str]:
    """Mọi mảnh cần dịch: nội dung, tiêu đề, tên mục của 720 đoạn và tên tác dụng phụ trong lớp thuốc."""
    texts: list[str] = []
    for r in load_rows():
        texts += [r["text"], r.get("title", ""), r.get("section", "")]
    kb = DrugKB()
    texts += sorted({kb.names[i] for i, kind in kb.kind.items() if kind == "Phenotype"})
    return list(dict.fromkeys(p for t in texts if t for p in T.pieces(t)[::2] if T.needs(p) and not p.startswith("Trang ")))


def save(memory: dict, failed: list[str]) -> None:
    tmp = T.MEMORY + ".tmp"
    with open(tmp, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"model": T.NAME, "failed": failed, "vi": dict(sorted(memory.items()))}, f, ensure_ascii=False, indent=0)
    os.replace(tmp, T.MEMORY)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--threads", type=int, default=5)
    args = ap.parse_args()
    if args.download:
        download()
    tr = T.Translator(threads=args.threads)
    manual = json.load(open(MANUAL, encoding="utf-8")) if os.path.isfile(MANUAL) else {}
    need = wanted()
    def ok(p: str) -> bool:      # bản dịch cũ được giữ lại nếu vẫn qua mọi phép kiểm tra hiện tại
        vi = T.polish(tr.memory.get(p) or "")
        return T.numbers_ok(p, vi) and T.terms_ok(p, vi) and T.plausible(p, vi)

    memory = {p: T.fix_by(p, T.polish(tr.memory[p])) for p in need if ok(p)} | {p: manual[p.rstrip(".")] for p in need if p.rstrip(".") in manual}
    todo = sorted((p for p in need if p not in memory), key=len)
    failed: list[str] = []
    print(f"{len(need)} mảnh, còn {len(todo)} mảnh phải dịch", flush=True)
    t0 = time.time()
    for i in range(0, len(todo), 64):
        part = todo[i:i + 64]
        for p, vi in zip(part, tr.run(part)):
            if vi is None:
                failed.append(p)
            else:
                memory[p] = vi
        save(memory, failed)
        print(f"{min(i + 64, len(todo))}/{len(todo)}  {time.time() - t0:.0f}s  chưa đạt: {len(failed)}", flush=True)
    save(memory, failed)


if __name__ == "__main__":
    main()
