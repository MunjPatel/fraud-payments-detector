# Payments Fraud Detector

Payments fraud classifier with LightGBM, precision@k, and ops-oriented evaluation metrics.

## Quick start

```bash
pip install -r requirements.txt
python scripts/run_mvp.py
streamlit run app/dashboard.py
pytest tests -q
```

Committed artifacts under `outputs/` (when present) power the demo dashboard.
