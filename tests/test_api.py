from unittest.mock import Mock

import numpy as np
from fastapi.testclient import TestClient

from apps import main

client = TestClient(main.app)
row = {'injury': 0, 'recovery_days': 3, 'rating_before_clean': 75, 'age': 25, 'position': 1}


def test_missing_model(monkeypatch):
    monkeypatch.delenv("FORMCHECK_MODEL", raising=False)
    main.get_model.cache_clear()
    assert client.post("/predict", json=row).status_code == 503


def test_invalid_features():
    invalid = dict(row, position=4)
    assert client.post("/predict", json=invalid).status_code == 422


def test_positive_column(monkeypatch):
    model = Mock(classes_=[1, 0])
    model.predict_proba.return_value = np.array([[0.8, 0.2]])
    model.predict.return_value = [1]
    monkeypatch.setattr(main, "get_model", lambda: model)
    result = client.post("/predict", json=row).json()
    assert result["risk_probability"] == 80
