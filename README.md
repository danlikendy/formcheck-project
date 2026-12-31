# FormCheck

[Football results by season](https://danlikendy.github.io/formcheck-project/) · [Benchmark](benchmark.py) · [Fold metrics](results.json)

Can a team's previous three goal differences help predict a loss in the first match a player misses? On 485 later-season episodes the historical loss rate achieved a Brier score of **0.2393**. Logistic regression scored **0.2441**. Lower is better.

## Reproduce

Use Python 3.12 or 3.13 in a virtual environment from the repository root.

```sh
python -m pip install -r requirements.txt
python benchmark.py
python -m pytest -q
python -m uvicorn apps.main:app --host 127.0.0.1
```

Open [the aggregate report](http://127.0.0.1:8000/results) or run `streamlit run apps/streamlit_app.py`. Both read the same checked-in results. The optional Docker Compose service only packages the report and API.

## Design

Read five columns from the repository CSV. Season defines splits. Match1_missed_match_Result defines the target. Only the three pre-injury goal differences enter the classifier. Exclude two unknown outcomes. Use the first season for training and evaluate the next four in expanding windows. Fit missing-value handling inside each training window. Compare against the preceding seasons' pooled loss fraction.

Repeated episodes may share a fixture. These are episode-weighted estimates. Season boundaries cannot verify exact feature or result availability at kickoff. This comparison cannot estimate an injury probability or the causal effect of absence.

## Compatibility

The historical notebook predicts match losses, even though the former UI described injury risk. Its use of recovery duration, pre-split category encoding and a random holdout makes its scores unsuitable for prospective claims. The archived notebook and model remain for provenance. The application never loads the pickle. The old POST /predict returns 410. GET /results serves only aggregate football results.
