"""Tab Xét nghiệm: LSTM dự báo đường huyết và CNN xem ảnh đáy mắt."""
import os

import numpy as np
import pytest

from project01.mas import lab

needs_lstm = pytest.mark.skipif(not os.path.isfile(lab.LSTM_FILE), reason="chưa có mô hình LSTM")
needs_cnn = pytest.mark.skipif(not os.path.isfile(lab.CNN_FILE), reason="chưa có mô hình CNN")


@pytest.mark.parametrize("pred, last, level", [(65, 90, "danger"), (76, 90, "warn"), (76, 70, "ok"), (120, 110, "ok"), (200, 170, "warn")])
def test_glucose_levels(pred, last, level):
    assert lab.glucose_note(pred, last)["level"] == level


@needs_lstm
def test_forecast_follows_the_trend_and_rejects_bad_input():
    assert lab.glucose({"values": [176, 165, 152, 138, 124, 110, 97, 86]})["pred"] < 86
    for bad in ([100] * 7, [100] * 7 + [900]):
        with pytest.raises(ValueError):
            lab.glucose({"values": bad})


@needs_lstm
def test_real_samples_match_the_reported_error():
    """300 đoạn ngẫu nhiên phải cho sai số gần số đã công bố, và tốt hơn cách đoán giữ nguyên."""
    rows = [lab.glucose_sample({"seed": s}) for s in range(300)]
    rmse = np.sqrt(np.mean([r["error"] ** 2 for r in rows]))
    assert abs(rmse - lab.status()["glucose"]["rmse"]) < 2.5 and rmse < np.sqrt(np.mean([r["naive_error"] ** 2 for r in rows]))


@needs_cnn
def test_eye_result_is_consistent_and_strange_pictures_are_flagged():
    from tieuluan.demo import ch3
    pick = lab.eyes({"seed": 3})["images"][0]
    r = lab.eye({"index": pick["index"]})
    assert r["grade"] == int(np.argmax([p["p"] for p in r["proba"]])) and r["see_doctor"] == (r["grade"] >= 2) and r["advice"] == lab.EYE_ADVICE[r["grade"]] and r["warning"] is None
    assert lab.eye({"image": pick["src"]})["warning"] is None                          # chính ảnh đáy mắt tải lên lại
    cat = ch3.data_url(ch3.load("cifar")[0][3])
    assert lab.eye({"image": cat})["warning"] and lab.eye({"image": cat, "masked": True})["warning"] is None
