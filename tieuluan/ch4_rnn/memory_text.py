"""Số liệu và đoạn văn của mục 4.3.4 và 4.4.5 (thí nghiệm nhớ xa), sinh từ results/tieuluan/ch4_rnn/memory.json.

Các đoạn thảo luận được ghép có điều kiện từ kết quả: nếu kết quả thay đổi (ví dụ chạy lại với hạt giống khác)
thì câu chữ tự đổi theo, không có nhận định nào được gõ cứng.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from common.paths import RESULTS
from tieuluan.report.fmt import md_table, vn, vn_int, vn_pct

OUT = RESULTS / "tieuluan" / "ch4_rnn"
ORDER = ["SimpleRNN", "LSTM", "LSTM (b_f = 4)", "GRU"]
KEY = {"SimpleRNN": "rnn", "LSTM": "lstm", "LSTM (b_f = 4)": "lstm_fb", "GRU": "gru"}
SOLVED, CHANCE = 0.95, 0.25


def sci(x: float) -> str:
    """Số rất lớn / rất nhỏ kiểu khoa học: 3,2·10⁻⁷."""
    if 0.01 <= abs(x) < 1000:
        return vn(x, 2)
    mant, exp = f"{x:.1e}".split("e")
    sup = str(int(exp)).translate(str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹"))
    return f"{mant.replace('.', ',')}·10{sup}"


def sigmoid(x: float) -> float:
    return 1 / (1 + np.exp(-x))


def reach(row: pd.Series) -> tuple[int | None, int | None]:
    """(T lớn nhất mà mọi T nhỏ hơn hoặc bằng đều đạt ≥ 95%, T nhỏ nhất bắt đầu rớt dưới 95%)."""
    last = None
    for T, a in row.items():
        if a < SOLVED:
            return last, T
        last = T
    return last, None


def memory_sentence(name: str, row: pd.Series) -> str:
    solved, broken = reach(row)
    if broken is None:
        return f"{name} đạt từ 95% trở lên ở mọi độ dài thử, đến T = {solved}"
    at = row[broken]
    level = "xấp xỉ mức đoán bừa" if at < CHANCE + 0.1 else "chưa ổn định"
    if solved is None:
        return f"{name} không đạt 95% ngay từ T = {broken} ({vn_pct(at, 0)}, {level})"
    return f"{name} đạt từ 95% trở lên đến T = {solved}, còn ở T = {broken} chỉ {vn_pct(at, 0)} ({level})"


def seed_gaps(acc: pd.DataFrame) -> str:
    """Các ô (mô hình, T) mà hai hạt giống cho kết quả khác hẳn nhau (chênh hơn 50 điểm %)."""
    gaps = []
    for (name, T), g in acc.groupby(["model", "T"]):
        if g.accuracy.max() - g.accuracy.min() > 0.5:
            lo, hi = sorted(g.accuracy)[0], sorted(g.accuracy)[-1]
            gaps.append(f"{name} ở T = {T} ({vn_pct(hi, 0)} và {vn_pct(lo, 0)})")
    return "; ".join(gaps)


def versus_rnn(reaches: dict) -> str:
    """So từng mạng có cổng với SimpleRNN theo T lớn nhất đạt 95%."""
    base, parts = reaches["SimpleRNN"], []
    for n in ORDER[1:]:
        word = "xa hơn" if reaches[n] > base else "bằng" if reaches[n] == base else "kém hơn"
        parts.append(f"{n} {word} (T = {reaches[n]})")
    return f"So với SimpleRNN (T = {base}), " + ", ".join(parts) + ". "


def discussion(acc: pd.DataFrame, table: pd.DataFrame, steps: pd.DataFrame, cfg: dict) -> str:
    parts = [memory_sentence(n, table.loc[n]) for n in ORDER]
    text = "Bảng 4.2 cho thấy: " + "; ".join(parts) + ". "
    reaches = {n: (reach(table.loc[n])[0] or 0) for n in ORDER}
    text += versus_rnn(reaches)
    if all(reaches[n] > reaches["SimpleRNN"] for n in ORDER[1:]):
        text += "Cả ba mạng có cổng đều nhớ xa hơn SimpleRNN, đúng với phân tích ở mục 4.3.2. "
    elif any(reaches[n] > reaches["SimpleRNN"] for n in ORDER[1:]):
        text += ("Như vậy lợi thế của kiến trúc có cổng không tự có: nó phụ thuộc vào khởi tạo và tối ưu, và trong thí nghiệm này "
                 "chỉ xuất hiện ở cấu hình được khởi tạo để nghiêng về \"nhớ\". ")
    else:
        text += ("SimpleRNN không kém mạng có cổng trong thí nghiệm này: với cờ đánh dấu bước đầu, bộ tối ưu Adam và cắt chuẩn gradient, "
                 "các độ dài thử chưa đủ lớn để tiêu biến gradient chặn hẳn việc học. ")
    b1, b4 = reaches["LSTM"], reaches["LSTM (b_f = 4)"]
    if b1 < b4:
        T_fail = reach(table.loc["LSTM"])[1]
        f1, f4 = sigmoid(1.0), sigmoid(cfg["forget_bias_high"])
        text += (f"Hai LSTM chỉ khác độ lệch khởi tạo của cổng quên, vậy mà LSTM với b_f = 1 dừng ở T = {b1} còn LSTM với "
                 f"b_f = {vn(cfg['forget_bias_high'], 0)} đạt T = {b4}. Lý do nằm ở công thức (4.15): lúc khởi tạo, tín hiệu đi dọc "
                 f"băng chuyền qua T − 1 bước bị nhân với tích các cổng quên, tức σ(1)^{T_fail - 1} = {sci(f1 ** (T_fail - 1))} so với "
                 f"σ({vn(cfg['forget_bias_high'], 0)})^{T_fail - 1} = {sci(f4 ** (T_fail - 1))} ở T = {T_fail}. "
                 "Cổng quên mặc định chưa đủ \"nghiêng về giữ\" cho chuỗi dài; cần khởi tạo b_f lớn hoặc huấn luyện lâu hơn "
                 "[@jozefowicz2015; @tallec2018chrono]. ")
    else:
        text += "Hai cách khởi tạo cổng quên cho kết quả tương đương trong các độ dài thử. "
    gaps = seed_gaps(acc)
    if gaps:
        text += (f"Kết quả khá nhạy với hạt giống: hai hạt giống cho kết quả khác hẳn nhau ở {gaps}; vì vậy các con số ở Bảng 4.2 chỉ nên đọc "
                 "theo xu hướng. ")
    ref = 20 if 20 in steps.columns else steps.columns[len(steps.columns) // 2]
    pieces = [f"{n} {vn_int(round(steps.loc[n, ref]))}" for n in ORDER]
    text += (f"Về tốc độ, số bước huấn luyện trung bình để đạt 99% ở T = {ref} (tối đa {vn_int(cfg['max_steps'])}; "
             "đạt trần nghĩa là chưa giải xong) là: " + "; ".join(pieces) + ". "
             f"Mọi \"không giải được\" ở trên hiểu là chưa giải được trong {vn_int(cfg['max_steps'])} bước và {cfg['seeds']} hạt giống, "
             "không phải bằng chứng rằng bài toán không thể giải.")
    return text


def profile_ratio(prof: list[float]) -> float:
    return prof[0] / prof[-1]


def per_step(prof: list[float]) -> float:
    """Hệ số nhân gradient mỗi bước lùi, ước lượng từ bước đầu tiên còn khác 0 đến bước T."""
    j = next(i for i, x in enumerate(prof) if x > 0)
    return (prof[j] / prof[-1]) ** (1 / (len(prof) - 1 - j))


def ratio_str(prof: list[float]) -> str:
    """Tỉ số ‖∂L/∂h₁‖/‖∂L/∂h_T‖; bằng 0 khi gradient ở bước 1 nhỏ hơn giới hạn số thực 32 bit."""
    return "0 (dưới giới hạn số thực 32 bit, ≈ 10⁻⁴⁵)" if prof[0] == 0 else sci(profile_ratio(prof))


def classify(prof: list[float]) -> str:
    r = profile_ratio(prof)
    return "tiêu biến" if r < 0.01 else "bùng nổ" if r > 10 else "giữ được độ lớn"


def gradient_text(g: dict, acc: pd.DataFrame) -> str:
    T = g["T"]
    names = {**{KEY[n]: n for n in ORDER}, "relu_rnn": "RNN ReLU"}
    order = ("rnn", "lstm", "lstm_fb", "gru", "relu_rnn")
    parts = [f"{names[k]} {ratio_str(g['init'][k])} ({classify(g['init'][k])}; mỗi bước lùi nhân khoảng {vn(per_step(g['init'][k]), 3)})"
             for k in order]
    text = (f"Hình 4.4 vẽ chuẩn trung bình của ∂L/∂hₜ trên 256 chuỗi độ dài T = {T}. Tỉ số giữa bước 1 và bước T lúc khởi tạo "
            f"(trung bình 3 hạt giống) là: " + "; ".join(parts) + ". ")
    vanished = [names[k] for k in order[:4] if classify(g["init"][k]) == "tiêu biến"]
    if "SimpleRNN" in vanished:
        text += ("SimpleRNN với ma trận hồi quy khởi tạo mặc định của PyTorch (phần tử đều trong ±1/√32, bán kính phổ khoảng 0,6) tiêu biến "
                 "nặng đúng như tích Jacobian (4.7) dự đoán. ")
    if any(n in vanished for n in ("LSTM", "GRU")):
        text += (f"Điều đáng chú ý là {' và '.join(n for n in ('LSTM', 'GRU') if n in vanished)} cũng tiêu biến lúc khởi tạo: "
                 f"cổng quên σ(1) ≈ 0,73 của LSTM và cổng cập nhật ≈ 0,5 của GRU chỉ giữ lại một phần trạng thái cũ ở mỗi bước, và phần ấy "
                 "nhân lên theo hàm mũ. Cấu trúc cổng chỉ chữa được tiêu biến khi cổng thực sự nghiêng về giữ. ")
    if classify(g["init"]["lstm_fb"]) == "giữ được độ lớn":
        text += (f"LSTM với b_f = 4 giữ được gradient đến tận bước 1 (tỉ số {sci(profile_ratio(g['init']['lstm_fb']))}), phù hợp với công thức (4.15). ")
    seed0 = acc[(acc["T"] == T) & (acc.seed == 0)].set_index("kind").accuracy
    solved = [k for k in KEY.values() if seed0.get(k, 0) >= 0.95]
    trained = ", ".join(f"{names[k]} {ratio_str(g['trained'][k])}" for k in g["trained"])
    text += (f"Sau huấn luyện (mô hình hạt giống 0 ở T = {T}), tỉ số là {trained}. "
             f"Các mạng giải được bài toán ({', '.join(names[k] for k in solved) if solved else 'không mạng nào'}) có tỉ số không quá nhỏ, "
             "nghĩa là huấn luyện đã mở được đường cho gradient chảy về bước 1; mạng không giải được vẫn tiêu biến.")
    if g["init"]["relu_rnn"] and classify(g["init"]["relu_rnn"]) == "bùng nổ":
        text += (f" Chiều ngược lại, RNN ReLU với ma trận hồi quy {vn(g.get('gain', 0), 2)}·I khuếch đại gradient về phía bước 1 "
                 f"khoảng {sci(profile_ratio(g['init']['relu_rnn']))} lần: bùng nổ.")
    return text.strip()


def loss_str(x: float) -> str:
    return "dưới 0,001" if x < 0.001 else vn(x, 3)


def clipping_text(c: dict) -> str:
    n, k = c["no_clip"], c["clip_1"]
    finite = [x for x in n["grad_norm"] if np.isfinite(x)]
    n_loss = [x for x in n["loss"] if np.isfinite(x)]
    k_loss = float(np.mean(k["loss"][-50:]))
    n_ok = n["steps_done"] >= len(k["loss"])
    if not n_ok:
        no = (f"Không cắt, quá trình huấn luyện hỏng sau {n['steps_done']} bước (loss thành NaN); chuẩn gradient lớn nhất ghi được là "
              f"{sci(max(finite))}")
    else:
        no = (f"Không cắt, chuẩn gradient lên tới {sci(max(finite))} và loss không giảm (trung bình 50 bước cuối {vn(np.mean(n_loss[-50:]), 3)}; "
              f"ln 4 = {vn(np.log(4), 3)} là mức đoán bừa), độ chính xác cuối {vn_pct(n['accuracy'], 0)}")
    yes = (f"Với cắt chuẩn gradient c = 1, chuẩn gradient trước khi cắt vẫn lên tới {sci(max(k['grad_norm']))} nhưng mỗi bước cập nhật "
           f"bị giới hạn, loss giảm xuống {loss_str(k_loss)} và độ chính xác đạt {vn_pct(k['accuracy'], 0)}")
    if k["accuracy"] < 0.5:
        yes += ": cắt gradient giữ được sự ổn định nhưng trong số bước thử mạng chưa học được nhiệm vụ"
    after = float(np.median(finite[5:])) if len(finite) > 10 else float("nan")
    stuck = (f" Sau những bước đầu, chuẩn gradient của lần không cắt chỉ còn khoảng {vn(after, 2)} và loss đứng yên: một bước cập nhật quá lớn "
             "đã đẩy trọng số ra xa và mạng không hồi phục được." if n_ok and after < 1 else "")
    return (f"Hình 4.5 so sánh hai lần huấn luyện cùng cấu hình (RNN ReLU, ma trận hồi quy {vn(c['gain'], 2)}·I, SGD với tốc độ học "
            f"{vn(c['lr'], 2)}, T = {c['T']}), chỉ khác việc có cắt chuẩn gradient hay không. {no}.{stuck} {yes}. "
            "Cắt chuẩn gradient chỉ chữa bùng nổ; nó không làm tín hiệu tiêu biến mạnh lên, nên không thay được kiến trúc có cổng.")


def gates_text(m: dict, table: pd.DataFrame) -> str:
    gates = m["gates"]
    i, f, c = np.array(gates["i"]), np.array(gates["f"]), np.array(gates["c"])
    units, T = gates["units"], len(f)
    i1, il = i[0, units].mean(), i[1:, units].mean()
    fl, fmin = f[1:, units].mean(), f[1:, units].min()
    c1, cmid, cend = (np.abs(c[k, units]).mean() for k in (0, T // 2, T - 1))
    name = "LSTM (b_f = 4)" if gates["kind"] == "lstm_fb" else "LSTM"
    acc = table.loc[name, T] if T in table.columns else float("nan")
    ok = "đúng" if gates["symbol"] == gates["predicted"] else "sai"
    text = (f"Để thấy cổng làm việc ra sao khi thật sự phải nhớ, ta mở {name} đã huấn luyện ở T = {T} "
            f"(độ chính xác trung bình hai hạt giống {vn_pct(acc, 0)}; mô hình đem phân tích là hạt giống 0) và đọc giá trị cổng trên một chuỗi, "
            f"lấy trung bình 6 đơn vị có |cₜ| cuối chuỗi lớn nhất (Hình 4.7). Cổng quên ở các bước sau trung bình {vn(fl, 3)} "
            f"(thấp nhất {vn(fmin, 2)}): ô nhớ gần như không bị xóa suốt {T - 1} bước nhiễu, đúng với vai trò mô tả ở mục 4.4.3. ")
    if i1 > il + 0.2:
        text += (f"Cổng vào mở rộng ở bước 1 ({vn(i1, 2)}) rồi hạ xuống ({vn(il, 2)}) ở các bước sau, tức mạng ghi ký hiệu đầu rồi bảo vệ ô nhớ. ")
    else:
        text += (f"Cổng vào không đóng lại sau bước 1 ({vn(i1, 2)} ở bước 1, {vn(il, 2)} ở các bước sau), nên ô nhớ không đứng yên: "
                 f"độ lớn |cₜ| tăng dần từ {vn(c1, 1)} ở bước 1 qua {vn(cmid, 1)} ở giữa chuỗi đến {vn(cend, 1)} ở cuối, vì các bước nhiễu tiếp tục được "
                 "cộng dồn vào băng chuyền mà không bị xóa. Đây là cách giải khác với hình dung \"ghi một lần rồi giữ\": thông tin về ký hiệu đầu "
                 "nằm trong mẫu cộng dồn chứ không phải một giá trị đứng yên. ")
    text += f"Chuỗi minh họa được dự đoán {ok}."
    return text


def memory_values(v: dict, t: dict) -> None:
    m = json.loads((OUT / "memory.json").read_text(encoding="utf-8"))
    acc, cfg = pd.DataFrame(m["accuracy"]), m["config"]
    table = acc.groupby(["model", "T"]).accuracy.mean().unstack("T")
    steps = acc.groupby(["model", "T"]).steps.mean().unstack("T")
    t["ch4.memory"] = md_table(["Mô hình"] + [f"T = {T}" for T in table.columns],
                               [[n] + [vn_pct(x, 0) for x in table.loc[n]] for n in ORDER])
    g, c, gates = m["gradients"], m["clipping"], m["gates"]
    g["gain"] = cfg["gain"]
    v["ch4.grad_T"], v["ch4.clip_T"] = g["T"], c["T"]
    v["ch4.clip_gain"] = vn(c["gain"], 2)
    v["ch4.memory_intro"] = (
        "Để quan sát tận mắt hiện tượng này, chương dùng một bài toán tổng hợp có độ khó điều chỉnh được. Ở bước 1, mạng nhận một trong "
        "4 ký hiệu (mã one-hot, kèm một cờ đánh dấu \"đây là bước đầu\"); T − 1 bước sau là các ký hiệu ngẫu nhiên đóng vai nhiễu; ở "
        "bước cuối mạng phải nói lại ký hiệu của bước 1. Đoán bừa đúng 25%. Muốn làm được, thông tin phải sống sót qua T − 1 lần cập nhật "
        "trạng thái, và khi huấn luyện, gradient từ bước cuối phải đi ngược T − 1 bước về tận bước 1; tăng T là tăng độ khó mà không đổi "
        f"dữ liệu nào khác. Bốn mạng một lớp {cfg['hidden']} đơn vị ẩn cùng lớp tuyến tính ở đầu ra được huấn luyện bằng Adam (tốc độ học "
        f"{vn(cfg['lr'], 3)}, lô 64, cắt chuẩn gradient c = 1) trên dữ liệu sinh mới ở mỗi bước, dừng khi đạt 99% hoặc sau "
        f"{vn_int(cfg['max_steps'])} bước: SimpleRNN, LSTM với độ lệch cổng quên khởi tạo b_f = 1 (mặc định của Keras), LSTM với "
        f"b_f = {vn(cfg['forget_bias_high'], 0)} (σ({vn(cfg['forget_bias_high'], 0)}) ≈ {vn(sigmoid(cfg['forget_bias_high']), 2)}) và GRU. "
        f"Mỗi cấu hình chạy {cfg['seeds']} hạt giống với T = {', '.join(str(T) for T in m['lengths'])}; "
        f"toàn bộ thí nghiệm mất {vn(m['seconds'] / 60, 0)} phút trên CPU.")
    v["ch4.memory_discussion"] = discussion(acc, table, steps, cfg)
    v["ch4.gradient_discussion"] = gradient_text(g, acc)
    v["ch4.clipping_discussion"] = clipping_text(c)
    v["ch4.memory_gates_text"] = gates_text(m, table)
    evidence_values(v, m, table)


def collapse(row: pd.Series) -> int | None:
    """T nhỏ nhất mà độ chính xác trung bình dưới 50%."""
    return next((T for T, a in row.items() if a < 0.5), None)


def evidence_values(v: dict, m: dict, table: pd.DataFrame) -> None:
    g, c, cfg = m["gradients"], m["clipping"], m["config"]
    T, bf = g["T"], vn(cfg["forget_bias_high"], 0)
    k_loss = float(np.mean(c["clip_1"]["loss"][-50:]))
    n_ok = c["no_clip"]["steps_done"] >= len(c["clip_1"]["loss"])
    no_clip = (f"loss không giảm (độ chính xác {vn_pct(c['no_clip']['accuracy'], 0)})" if n_ok
               else f"loss thành NaN sau {c['no_clip']['steps_done']} bước")
    rnn_solved, rnn_broken = reach(table.loc["SimpleRNN"])
    rnn_part = f"SimpleRNN đạt từ 95% trở lên đến T = {rnn_solved}" if rnn_solved else "SimpleRNN không đạt 95% ở mọi T thử"
    if rnn_broken:
        rnn_part += f" và rớt xuống {vn_pct(table.loc['SimpleRNN', rnn_broken], 0)} ở T = {rnn_broken}"
    ratios = "; ".join(f"{n} {ratio_str(g['init'][KEY[n]])}" for n in ("SimpleRNN", "LSTM", "LSTM (b_f = 4)", "GRU"))
    v["ch4.q16_evidence"] = (
        f"Trên bài toán nhớ ký hiệu đầu (Bảng 4.2), {rnn_part}. Lúc khởi tạo, tỉ số ‖∂L/∂h₁‖/‖∂L/∂h_T‖ ở T = {T} là: {ratios} (Hình 4.4). "
        f"Chiều bùng nổ: RNN ReLU với ma trận hồi quy {vn(c['gain'], 2)}·I có tỉ số {sci(profile_ratio(g['init']['relu_rnn']))}; khi huấn luyện, "
        f"nếu không cắt gradient thì {no_clip}, còn cắt chuẩn gradient c = 1 cho loss {loss_str(k_loss)} và độ chính xác "
        f"{vn_pct(c['clip_1']['accuracy'], 0)} (Hình 4.5).")
    gates = m["gates"]
    i, f = np.array(gates["i"]), np.array(gates["f"])
    units = gates["units"]
    name = "LSTM (b_f = 4)" if gates["kind"] == "lstm_fb" else "LSTM"
    low = collapse(table.loc["LSTM"])
    contrast = (f" LSTM với b_f = 1 chỉ còn {vn_pct(table.loc['LSTM', low], 0)} ở T = {low}, cho thấy khởi tạo cổng quên quyết định "
                "khả năng nhớ xa." if low else "")
    v["ch4.q17_evidence"] = (
        f"Ở bài nhớ ký hiệu đầu, {name} đạt {vn_pct(table.loc[name, len(f)], 0)} ở T = {len(f)} (trung bình hai hạt giống); trên chuỗi minh họa, "
        f"cổng quên của các đơn vị nhớ trung bình {vn(f[1:, units].mean(), 3)} suốt các bước nhiễu (Hình 4.7), tức ô nhớ gần như không bị xóa.{contrast}")
    solved = {n: reach(table.loc[n])[0] for n in ORDER}
    v["ch4.summary_memory"] = (
        "trên bài toán nhớ ký hiệu đầu, T lớn nhất mà độ chính xác đạt 95% là "
        + ", ".join(f"{solved[n]} ({n})" if solved[n] else f"không có ({n})" for n in ORDER)
        + f"; tiêu biến gradient (SimpleRNN {ratio_str(g['init']['rnn'])}) và bùng nổ gradient (tỉ số {sci(profile_ratio(g['init']['relu_rnn']))} "
        f"ở RNN ReLU) đo được trực tiếp, và cắt chuẩn gradient đưa độ chính xác của mạng bùng nổ từ {vn_pct(c['no_clip']['accuracy'], 0)} lên "
        f"{vn_pct(c['clip_1']['accuracy'], 0)}.")
    for name_, key in KEY.items():
        s = reach(table.loc[name_])[0]
        v[f"ch4.mem_{key}_max_solved"] = s if s else "không có"
