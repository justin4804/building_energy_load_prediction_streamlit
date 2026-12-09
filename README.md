# Building Energy Load Estimator (Streamlit)
AIT511 Project-II - Problem 4.5. Predicts **Heating Load** and **Cooling Load** of a simulated building from design parameters
(UCI Energy Efficiency data, https://archive.ics.uci.edu/dataset/242/energy+efficiency). Educational use only. The dataset itself is not included.

## Folder layout
```
app.py                  the application (edit MODEL_CONFIG at the top to swap models)
shapes.csv              the 12 base building shapes (their five geometry inputs are fixed together)
models/                 trained model files (.joblib)
results/                team_results.csv (model comparison), feature_importance.csv
assets/                 residual plots shown in the app
requirements.txt
```

## 1. Run locally
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt                        # first pin scikit-learn to the version used for training (see the file)
streamlit run app.py                                   # opens http://localhost:8501
```

## 2. What the app contains
- **Predict:** choose a building shape, orientation and glazing in the sidebar; both predictions are shown.
- **Model performance:** comparison table and chart of all team models (MAE/RMSE/R2) and residual plots.
- **Feature importance:** permutation importance for the models.
- **About and limitations:** problem, intended use, preprocessing and limitations.

## 3. Swapping models (if a different model scores better)
Per target (heating and cooling are independent):
1. Put the new `.joblib` file in `models/`.
2. Edit `MODEL_CONFIG` at the top of `app.py` (`file`, `label`, `owner`).
3. Add/update its row in `results/team_results.csv` (and its rows in `results/feature_importance.csv`, same columns) and replace `assets/residuals_<target>.png`.
4. Re-run and check the predictions are plausible (Heating about 6-43, Cooling about 11-48).

Model file format: `joblib.dump({"model": fitted_model_or_pipeline, "features": [column names]}, "file.joblib")`, or a fitted Pipeline trained on a DataFrame.
Save the **whole** Pipeline (scaler, encoders, polynomial features + estimator). Accepted column names: `Relative_Compactness, Surface_Area, Wall_Area, Roof_Area,
Overall_Height, Orientation, Glazing_Area, Glazing_Dist` (or `Glazing_Distribution`, or `X1`...`X8`); add other spellings to `ALIASES` in `app.py`.
Use the same scikit-learn version as the training environment.
