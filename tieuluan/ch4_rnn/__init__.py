"""Chương 4 – Mạng nơ-ron hồi quy RNN và LSTM: dự báo chuỗi giá cổ phiếu và các thí nghiệm về bộ nhớ.

Các mô-đun:
- data.py        : tải giá ngày (yfinance), làm sạch, tạo đặc trưng, chia theo thời gian, cửa sổ trượt
- models.py      : SimpleRNN, LSTM, GRU, CNN-1D, Transformer nhỏ (PyTorch) và LSTM bằng Keras
- train.py       : vòng huấn luyện chung (dừng sớm, cắt gradient)
- stats.py       : chỉ số đánh giá và kiểm định ý nghĩa (Diebold–Mariano, bootstrap khối)
- experiments.py : thí nghiệm dự báo cổ phiếu (hồi quy lợi suất và phân loại hướng)
- memory.py      : thí nghiệm nhớ xa, tiêu biến và bùng nổ gradient (Câu 16)
- inspect_states.py : đọc cổng LSTM, ô nhớ và trạng thái ẩn trên chuỗi thật (Câu 15, 17)
- figures.py, values.py, build_notebook.py : hình, số liệu cho báo cáo, notebook
"""
