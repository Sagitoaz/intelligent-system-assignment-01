"""Mô phỏng cùng một bài toán phân công nhiệm vụ theo ba kiến trúc hệ đa agent: tập trung, phi tập trung, phân cấp.

Bài toán: sàng lọc tiểu đường cho N bệnh nhân. Hồ sơ mỗi bệnh nhân phải đi qua ba bước nối tiếp, mỗi bước do một loại
agent thực thi: dự đoán nguy cơ (predictor) -> tra cứu tri thức (knowledge) -> soạn phản hồi (responder).
Các agent cùng loại có tốc độ khác nhau, và một số agent có thể hỏng (dừng hẳn) ở thời điểm ngẫu nhiên.

  - Tập trung (centralized): một coordinator biết mọi agent, giao từng bước cho agent rảnh sớm nhất; mọi thông điệp
    đi qua nó và nó xử lý tuần tự (mỗi thông điệp tốn msg_cost đơn vị thời gian).
  - Phi tập trung (decentralized): không có coordinator; mỗi bệnh nhân có một agent quản lý hồ sơ riêng, tự tổ chức
    đấu thầu Contract Net cho từng bước (cfp -> propose -> accept/reject -> inform-done).
  - Phân cấp (hierarchical): agent cấp trên chia bệnh nhân cho các trưởng nhóm; mỗi trưởng nhóm điều phối tập trung
    một nhóm nhỏ agent. Trưởng nhóm hỏng thì cấp trên phát hiện sau một khoảng chờ và chuyển bệnh nhân sang nhóm khác.

Nói đơn giản: đây là mô phỏng sự kiện rời rạc (discrete-event): một hàng đợi ưu tiên theo thời gian chứa các việc
"bệnh nhân p sẵn sàng cho bước s lúc t"; lấy việc sớm nhất ra, giao cho agent, tính thời điểm xong, rồi đẩy bước
tiếp theo vào hàng đợi. Agent hỏng giữa chừng thì người giao việc chỉ biết khi quá hạn (timeout) và phải giao lại.
"""

from __future__ import annotations

import heapq
import itertools
import math
from dataclasses import dataclass, field

import numpy as np

from tieuluan.ch7_agents.acl import ACLMessage, MessageLog

KINDS = ("predictor", "knowledge", "responder")
TASKS = {"predictor": "predict-risk", "knowledge": "retrieve-guideline", "responder": "compose-advice"}
BASE_TIME = {"predictor": 1.0, "knowledge": 1.5, "responder": 1.0}   # thời gian chuẩn của mỗi bước (đơn vị tùy ý)
ARCHITECTURES = ("Tập trung", "Phi tập trung (Contract Net)", "Phân cấp")


@dataclass
class Config:
    n_per_type: int = 4            # số agent thực thi mỗi loại
    n_patients: int = 120
    msg_cost: float = 0.02         # thời gian một nút điều phối xử lý một thông điệp
    grace: float = 1.0             # chờ thêm bao lâu sau thời điểm dự kiến xong thì coi là agent hỏng (timeout)
    bid_window: float = 0.1        # thời gian chờ nhận giá trong Contract Net
    leader_timeout: float = 2.0    # cấp trên phát hiện trưởng nhóm hỏng sau bao lâu (nhịp tim)
    team_size: int = 2             # số agent mỗi loại trong một nhóm của kiến trúc phân cấp
    crash_fraction: float = 0.0    # tỉ lệ agent thực thi bị hỏng trong lượt chạy
    coordinator_crash: bool = False
    seed: int = 0

    @property
    def horizon(self) -> float:
        """Thời gian hoàn thành danh nghĩa (bước chậm nhất chia đều cho các agent) để rải thời điểm hỏng."""
        return self.n_patients * max(BASE_TIME.values()) / self.n_per_type


@dataclass
class Worker:
    name: str
    kind: str
    speed: float
    crash_at: float = math.inf
    free_at: float = 0.0

    @property
    def duration(self) -> float:
        return BASE_TIME[self.kind] / self.speed


def make_workers(cfg: Config) -> tuple[list[Worker], float]:
    """Tạo agent thực thi với tốc độ ngẫu nhiên và lịch hỏng; trả về thêm thời điểm hỏng của nút điều phối.

    Cùng seed thì ba kiến trúc nhận ĐÚNG cùng một bộ agent và cùng lịch hỏng, nên so sánh là công bằng.
    """
    rng = np.random.default_rng(cfg.seed)
    workers = [Worker(f"{kind}-{i + 1}", kind, float(rng.uniform(0.8, 1.2)))
               for kind in KINDS for i in range(cfg.n_per_type)]
    n_crash = int(round(cfg.crash_fraction * len(workers)))
    for idx in rng.choice(len(workers), n_crash, replace=False):
        workers[idx].crash_at = float(rng.uniform(0, cfg.horizon))
    coordinator_crash_at = float(rng.uniform(0, cfg.horizon)) if cfg.coordinator_crash else math.inf
    return workers, coordinator_crash_at


def execute(worker: Worker, t: float) -> tuple[float, bool]:
    """Agent nhận việc lúc t: xếp sau việc đang làm; trả về (thời điểm xong dự kiến, có xong thật không)."""
    finish = max(t, worker.free_at) + worker.duration
    worker.free_at = finish
    return finish, worker.crash_at > finish


@dataclass
class Coordinator:
    """Nút điều phối tập trung (coordinator của kiến trúc tập trung, hoặc trưởng nhóm của kiến trúc phân cấp)."""
    name: str
    workers: list[Worker]
    msg_cost: float
    crash_at: float = math.inf
    free_at: float = 0.0
    known_dead: set = field(default_factory=set)

    def dispatch(self, t: float, kind: str, log: MessageLog, conv: str):
        """Giao một bước cho agent cùng loại có thời điểm xong dự kiến sớm nhất (theo hiểu biết của coordinator).

        Coordinator xử lý tuần tự: nhận kết quả bước trước + gửi yêu cầu = 2 thông điệp, mỗi cái tốn msg_cost.
        Trả về (thời điểm xong, thành công?, agent) hoặc None nếu coordinator đã hỏng / không còn agent loại đó.
        """
        t_decide = max(t, self.free_at)
        candidates = [w for w in self.workers if w.kind == kind and w.name not in self.known_dead]
        if t_decide >= self.crash_at or not candidates:
            return None
        worker = min(candidates, key=lambda w: max(t_decide, w.free_at) + w.duration)
        self.free_at = t_decide + 2 * self.msg_cost
        log.send(ACLMessage("request", self.name, worker.name, {"task": TASKS[kind]}, conv,
                            protocol="fipa-request", time=self.free_at))
        finish, ok = execute(worker, self.free_at)
        if ok:
            log.send(ACLMessage("inform-done", worker.name, self.name, {"task": TASKS[kind]}, conv,
                                protocol="fipa-request", time=finish))
        return finish, ok, worker


def summarize(done: dict, cfg: Config, log: MessageLog, coordinators: list[str]) -> dict:
    """Các thước đo của một lượt chạy."""
    times = list(done.values())
    return {"completion": len(done) / cfg.n_patients,
            "makespan": max(times) if times else math.nan,
            "mean_latency": float(np.mean(times)) if times else math.nan,
            "messages": log.total,
            "coordinator_load": max((log.handled_by[c] for c in coordinators), default=0),
            "peak_node_load": max(log.handled_by.values())}


def run_centralized(cfg: Config, log: MessageLog | None = None) -> dict:
    log = log or MessageLog()
    workers, crash_at = make_workers(cfg)
    coord = Coordinator("coordinator", workers, cfg.msg_cost, crash_at)
    seq = itertools.count()
    queue = [(0.0, next(seq), pid, 0, None) for pid in range(cfg.n_patients)]
    done = {}
    for pid in range(cfg.n_patients):
        log.send(ACLMessage("request", f"patient-{pid}", coord.name, {"task": "screening"}, f"case-{pid}",
                            protocol="fipa-request"))
    while queue:
        t, _, pid, stage, failed = heapq.heappop(queue)
        if failed:                                   # quá hạn mà không có kết quả: ghi nhận agent đã hỏng
            coord.known_dead.add(failed)
        if stage == len(KINDS):
            if t < coord.crash_at:
                log.send(ACLMessage("inform", coord.name, f"patient-{pid}", {"status": "done"}, f"case-{pid}",
                                    protocol="fipa-request", time=t))
                done[pid] = t
            continue
        res = coord.dispatch(t, KINDS[stage], log, f"case-{pid}")
        if res is None:
            continue
        finish, ok, worker = res
        heapq.heappush(queue, (finish, next(seq), pid, stage + 1, None) if ok else
                       (finish + cfg.grace, next(seq), pid, stage, worker.name))
    return summarize(done, cfg, log, [coord.name])


def contract_net(t: float, manager: str, kind: str, workers: list[Worker], cfg: Config, log: MessageLog,
                 conv: str):
    """Một vòng Contract Net (Smith 1980) do agent quản lý hồ sơ khởi xướng.

    1) cfp phát cho mọi agent cùng loại; 2) agent còn sống trả giá = thời điểm có thể xong;
    3) sau bid_window, chấp nhận giá tốt nhất, từ chối các giá còn lại; 4) agent thắng thầu làm và báo inform-done.
    """
    group = [w for w in workers if w.kind == kind]
    log.broadcast("cfp", manager, [w.name for w in group], {"task": TASKS[kind], "deadline": round(t + cfg.bid_window, 3)},
                  conv, time=t)
    alive = [w for w in group if w.crash_at > t]          # agent đã hỏng không trả lời
    if not alive:
        return None
    t_award = t + cfg.bid_window
    eta = {w.name: max(t_award, w.free_at) + w.duration for w in alive}
    for w in alive:
        log.send(ACLMessage("propose", w.name, manager, {"eta": round(eta[w.name], 3)}, conv, time=t + cfg.bid_window / 2))
    winner = min(alive, key=lambda w: eta[w.name])
    log.send(ACLMessage("accept-proposal", manager, winner.name, {"task": TASKS[kind]}, conv, time=t_award))
    log.broadcast("reject-proposal", manager, [w.name for w in alive if w is not winner], {}, conv, time=t_award)
    finish, ok = execute(winner, t_award)
    if ok:
        log.send(ACLMessage("inform-done", winner.name, manager, {"task": TASKS[kind], "finished": round(finish, 3)},
                            conv, time=finish))
    return finish, ok, winner


def run_decentralized(cfg: Config, log: MessageLog | None = None) -> dict:
    log = log or MessageLog()
    workers, crash_at = make_workers(cfg)
    manager_crash = {pid: math.inf for pid in range(cfg.n_patients)}
    if cfg.coordinator_crash:                         # không có coordinator chung: hỏng một agent quản lý hồ sơ
        manager_crash[int(np.random.default_rng(cfg.seed + 1).integers(cfg.n_patients))] = crash_at
    seq = itertools.count()
    queue = [(0.0, next(seq), pid, 0) for pid in range(cfg.n_patients)]
    done = {}
    while queue:
        t, _, pid, stage = heapq.heappop(queue)
        if t >= manager_crash[pid]:
            continue
        if stage == len(KINDS):
            done[pid] = t
            continue
        res = contract_net(t, f"case-{pid}", KINDS[stage], workers, cfg, log, f"case-{pid}-step-{stage + 1}")
        if res is None:
            continue
        finish, ok, _ = res
        heapq.heappush(queue, (finish, next(seq), pid, stage + 1) if ok else (finish + cfg.grace, next(seq), pid, stage))
    return summarize(done, cfg, log, [f"case-{pid}" for pid in range(cfg.n_patients)])


def run_hierarchical(cfg: Config, log: MessageLog | None = None) -> dict:
    log = log or MessageLog()
    workers, crash_at = make_workers(cfg)
    n_teams = max(1, cfg.n_per_type // cfg.team_size)
    teams = [[w for w in workers if int(w.name.rsplit("-", 1)[1]) % n_teams == i] for i in range(n_teams)]
    leaders = [Coordinator(f"leader-{i + 1}", team, cfg.msg_cost) for i, team in enumerate(teams)]
    leaders[0].crash_at = crash_at                    # kịch bản "nút điều phối hỏng": hỏng trưởng nhóm 1
    top_free = 0.0
    owner, done = {}, {}
    seq = itertools.count()
    queue = []

    def delegate(t: float, pid: int, leader: Coordinator) -> None:
        """Cấp trên nhận/gửi 2 thông điệp (xử lý tuần tự) rồi giao bệnh nhân cho trưởng nhóm."""
        nonlocal top_free
        top_free = max(t, top_free) + 2 * cfg.msg_cost
        owner[pid] = leader
        log.send(ACLMessage("request", "top", leader.name, {"task": "screening", "patient": pid}, f"case-{pid}",
                            protocol="fipa-request", time=top_free))
        heapq.heappush(queue, (top_free, next(seq), "step", pid, 0, None, leader.name))

    for pid in range(cfg.n_patients):
        log.send(ACLMessage("request", f"patient-{pid}", "top", {"task": "screening"}, f"case-{pid}", protocol="fipa-request"))
        delegate(0.0, pid, leaders[pid % n_teams])
    if math.isfinite(crash_at):
        heapq.heappush(queue, (crash_at + cfg.leader_timeout, next(seq), "leader-lost", -1, 0, None, "top"))

    while queue:
        t, _, kind, pid, stage, failed, handler = heapq.heappop(queue)
        if kind == "leader-lost":                     # cấp trên phát hiện trưởng nhóm 1 im lặng: chuyển việc đi
            alive = [ld for ld in leaders if ld.crash_at > t]
            for p in [p for p, ld in owner.items() if ld is leaders[0] and p not in done]:
                if alive:
                    delegate(t, p, min(alive, key=lambda ld: sum(o is ld for o in owner.values())))
            continue
        leader = owner[pid]
        if handler != leader.name or t >= leader.crash_at:   # việc cũ của nhóm đã mất trưởng nhóm: bỏ qua
            continue
        if failed:
            leader.known_dead.add(failed)
        if stage == len(KINDS):
            log.send(ACLMessage("inform", leader.name, f"patient-{pid}", {"status": "done"}, f"case-{pid}", time=t))
            log.send(ACLMessage("inform", leader.name, "top", {"patient": pid, "status": "done"}, f"case-{pid}", time=t))
            done[pid] = t
            continue
        res = leader.dispatch(t, KINDS[stage], log, f"case-{pid}")
        if res is None:
            continue
        finish, ok, worker = res
        heapq.heappush(queue, (finish, next(seq), "step", pid, stage + 1, None, leader.name) if ok else
                       (finish + cfg.grace, next(seq), "step", pid, stage, worker.name, leader.name))
    return summarize(done, cfg, log, ["top"] + [ld.name for ld in leaders])


RUNNERS = dict(zip(ARCHITECTURES, (run_centralized, run_decentralized, run_hierarchical)))
