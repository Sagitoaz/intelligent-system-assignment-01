"""Demo web của tiểu luận: mỗi API trả đúng dạng, và số liệu demo khớp với kết quả đã lưu trong báo cáo."""
import json

import numpy as np
import pytest

from common.paths import GRAPH, MODELS, RESULTS
from tieuluan.demo.server import STATIC, call

needs_models = pytest.mark.skipif(not (MODELS / "tieuluan" / "ch6_gnn" / "random4_MLP.pt").exists(), reason="chưa có mô hình đã huấn luyện")
needs_graph = pytest.mark.skipif(not (GRAPH / "pubmed_nodes.jsonl").exists(), reason="chưa có data/graph")


def saved(name):
    return json.loads((RESULTS / "tieuluan" / f"{name}.json").read_text(encoding="utf-8"))


def test_unknown_routes_and_bad_input():
    for path in ("/api/ch9/x", "/api/ch7/khong-co", "/api/ch7"):
        with pytest.raises(LookupError):
            call(path, {})
    for path, body in (("ch7/mdp", {"gamma": 2}), ("ch7/mas", {"workers": 99}), ("ch7/trust", {"liars": 6})):
        with pytest.raises(ValueError):
            call("/api/" + path, body)


def test_static_files_exist():
    page = (STATIC / "index.html").read_text(encoding="utf-8")
    assert all((STATIC / f).is_file() and (f in page or f in (STATIC / "app.js").read_text(encoding="utf-8"))
               for f in ("app.js", "style.css", "charts.js", "stage.js"))


@needs_models
def test_diabetes_map_agrees_with_prediction():
    d = call("/api/ch2/diabetes", {"age_code": 9, "sex": "male", "bmi": 32})
    assert d["map"]["rows"][8][d["map"]["bmi"].index(32)] == pytest.approx(d["probability"], abs=1e-3)
    assert d["high_risk"] == (d["probability"] >= d["threshold"])


@needs_models
@pytest.mark.parametrize("dataset", ["fashion", "cifar", "derma", "retina"])
def test_images_probabilities(dataset):
    d = call("/api/ch3/predict", {"dataset": dataset, "index": 0})
    assert sum(p["p"] for p in d["proba"]) == pytest.approx(1, abs=1e-4)
    same = call("/api/ch3/predict", {"dataset": dataset, "image": d["src"]})             # gửi lại đúng ảnh đó như ảnh tải lên
    assert same["predicted"] == d["predicted"] and same["truth"] is None
    assert [p["p"] for p in same["proba"]] == pytest.approx([p["p"] for p in d["proba"]], abs=1e-4)


@needs_models
def test_retina_accuracy_matches_report():
    from tieuluan.ch3_cnn.train import predict_proba
    from tieuluan.demo.ch3 import load
    x, y, _, model, _, norm, _, reported = load("retina")
    assert (predict_proba(model, x, norm).argmax(1) == y).mean() == pytest.approx(reported, abs=1e-6)


@needs_models
@pytest.mark.parametrize("name", ["cgm", "pm25", "stocks"])
def test_lstm_reproduces_saved_forecast(name):
    from tieuluan.ch4_rnn.exp_deep import restore
    from tieuluan.demo.ch4 import series
    d, net, segments = series(name)
    part = {k: v[:288] if isinstance(v, np.ndarray) else v for k, v in d["test"].items()}
    pred = restore({**d, "test": part}, "test", net.forward(part["X"].astype(np.float64)))
    assert np.allclose(pred, saved(f"ch4_rnn/deep_{name}")["sample"]["pred"], atol=1e-3)
    assert segments


@needs_models
def test_glucose_flags_series_unlike_training_data():
    calm = call("/api/ch4/glucose", {"values": [105, 108, 118, 134, 153, 171, 186, 197]})
    cliff = call("/api/ch4/glucose", {"values": [105, 108, 118, 134, 153, 171, 186, 50]})
    assert not calm["unusual"] and cliff["unusual"]


@needs_models
def test_memory_view_isolates_first_symbol():
    d = call("/api/ch4/memory", {"symbol": 2, "length": 100})
    assert d["sequence"][0] == 2 and len(d["cells"]) == 32 and len(d["cells"][0]) == 100
    assert np.allclose(np.sum(d["unit"], axis=0), 0, atol=5e-3)                          # độ lệch so với trung bình bốn ký hiệu


@needs_models
@needs_graph
def test_gnn_graph_from_files_matches_report():
    from tieuluan.demo.ch6 import world
    methods = saved("ch6_gnn/node")["random4"]["runs"][0]["methods"]
    for name, accuracy in world().accuracy.items():
        assert accuracy == pytest.approx(methods[name]["test"]["accuracy"], abs=2e-3), name
    g = call("/api/ch6/galaxy", {})
    assert len(g["index"]) == len(g["label"]) == len(g["maps"][2]["xy"])


@needs_graph
def test_facts_from_files_match_neo4j_experiment():
    from tieuluan.demo.ch5 import files
    for row in saved("ch5_kg_rag/kb_link")["rows"]:                                       # 20 câu, đáp án từng lấy bằng Cypher
        got = files().facts(row["question"])["rows"]
        assert sorted(f"{r['s']} {r['p']} {r['o']}" for r in got) == sorted(row["facts"]), row["question"]


def test_replay_matches_simulation():
    d = call("/api/ch7/replay", {"crash": 0.4, "coordinator_crash": True, "patients": 30})
    for lane in d["lanes"]:
        assert len(lane["done"]) / d["patients"] == pytest.approx(lane["completion"])
        times = [m[0] for m in lane["messages"]]
        assert times == sorted(times)
