import re
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from apps.main import app, results
from benchmark import run, ROOT, COLUMNS, TARGET, evaluate

client = TestClient(app)


def test_routes():
    assert client.post("/predict", json={}).status_code == 410
    assert client.get("/results").json() == results()


def test_fold_results():
    saved = results()
    fresh = run()
    assert fresh["excluded"] == 2
    assert fresh["evaluated"] == 485
    assert [f["train"] for f in fresh["folds"]] == [169, 310, 438, 534]
    for actual, expected in zip(fresh["folds"], saved["folds"], strict=True):
        assert actual == pytest.approx(expected, abs=1e-6)


def test_future_outcomes_do_not_affect_earlier_folds():
    df = pd.read_csv(ROOT / "formcheck_data.csv", usecols=COLUMNS)
    prior = evaluate(df)
    last = df.Season == "2023/24"
    df.loc[last, TARGET] = df.loc[last, TARGET].replace({"lose": "win", "win": "lose"})
    assert evaluate(df)["folds"][:-1] == prior["folds"][:-1]


def test_page():
    page = (ROOT / "docs/index.html").read_text()
    cells = re.findall(
        r"<td>(.*?)</td>", page.replace("<strong>", "").replace("</strong>", "")
    )
    expected = []
    for f in results()["folds"]:
        expected.extend(
            [
                f["season"],
                f"{f['losses']} / {f['test']}",
                f"{f['baseline']:.4f}",
                f"{f['brier']:.4f}",
                f"{f['auc']:.3f}",
            ]
        )
    assert cells == expected
    for score in run()["weighted"].values():
        assert f"{score:.4f}" in page
