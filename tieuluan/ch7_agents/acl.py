"""Thông điệp kiểu FIPA-ACL và sổ ghi hội thoại dùng chung cho các mô phỏng của Chương 7.

Nói đơn giản: mỗi lần một agent "nói" với agent khác, ta tạo một ACLMessage ghi rõ hành động giao tiếp
(performative: cfp = mời chào giá, propose = trả giá, accept-proposal = chấp nhận, inform = thông báo kết quả...),
ai gửi, ai nhận, nội dung gì và thuộc cuộc hội thoại nào (conversation_id). MessageLog đếm và lưu các thông điệp
để đo số thông điệp của từng kiến trúc và in lại vết hội thoại Contract Net.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import asdict, dataclass, field

# Các performative dùng trong chương (một phần của 22 hành động giao tiếp trong FIPA Communicative Act Library).
PERFORMATIVES = ("request", "agree", "refuse", "inform", "failure", "cfp", "propose",
                 "accept-proposal", "reject-proposal", "inform-done")


@dataclass
class ACLMessage:
    """Một thông điệp FIPA-ACL tối giản: các trường bắt buộc theo FIPA SC00061G cộng thời điểm gửi để vẽ vết."""
    performative: str
    sender: str
    receiver: str
    content: dict
    conversation_id: str
    protocol: str = "fipa-contract-net"
    language: str = "json"
    ontology: str = "diabetes-screening"
    reply_with: str | None = None
    in_reply_to: str | None = None
    time: float = 0.0

    def __post_init__(self):
        if self.performative not in PERFORMATIVES:
            raise ValueError(f"Performative không hợp lệ: {self.performative}")

    def as_row(self) -> dict:
        """Dạng dict phẳng để ghi JSON / in bảng."""
        return asdict(self)


@dataclass
class MessageLog:
    """Sổ ghi thông điệp. Nói đơn giản: mọi agent cùng ghi vào đây để cuối cùng đếm được 'ai đã nói bao nhiêu'.

    keep=False thì chỉ đếm (nhanh, dùng khi mô phỏng hàng nghìn lần); keep=True thì lưu cả nội dung để in vết.
    """
    keep: bool = False
    messages: list[ACLMessage] = field(default_factory=list)
    handled_by: Counter = field(default_factory=Counter)   # số thông điệp mỗi nút phải xử lý (gửi + nhận)
    total: int = 0

    def send(self, msg: ACLMessage) -> ACLMessage:
        self.total += 1
        self.handled_by[msg.sender] += 1
        self.handled_by[msg.receiver] += 1
        if self.keep:
            self.messages.append(msg)
        return msg

    def broadcast(self, performative: str, sender: str, receivers, content: dict, conversation_id: str,
                  time: float, **kw) -> None:
        """Gửi cùng một thông điệp tới nhiều người nhận (ví dụ cfp phát cho mọi agent cùng loại)."""
        for r in receivers:
            self.send(ACLMessage(performative, sender, r, content, conversation_id, time=time, **kw))
