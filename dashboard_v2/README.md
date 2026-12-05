# Road Accident Severity Dashboard

Lives in `dashboard/` inside the project repo so it can import `train/` and `src/` directly.

```bash
pip install -r dashboard/requirements.txt
python dashboard/export_model.py          # once, and again when the final experiment finishes
streamlit run dashboard/app.py
```

`export_model.py` fits XGBoost with the project's own `fit_model` (same 80/20 split, seed 42),
reads the final strategy and threshold from `reports/FINAL_all_model_results_holdout.csv`
(override with `--strategy` / `--threshold`), and writes `model/severity_model.pkl` and
`model/model_meta.json`. The dashboard calls the pickled `transform` and `predict_proba`;
it never rebuilds encoders, imputers, location encodings or resampling.

Status: Scenario Simulator done. What-if, Explainability and Dataset Insights to follow.
