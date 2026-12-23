# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A scikit-learn regression model that predicts `Mental_Health_Score` from student social-media usage and lifestyle features, plus a small FastAPI service and a single-page UI that serve it. There is no package, build system, test suite or linter. Dependencies are not pinned. The code imports numpy, pandas, matplotlib, seaborn, scikit-learn, joblib, fastapi, pydantic and uvicorn.

The git repo root is the parent directory, and all the project code lives in this `python/` folder. Run everything from here, because the CSV, the model pickle and `index.html` are all loaded by relative path or from the file's own directory.

| File | Role |
|---|---|
| `ML_project.ipynb` | Training. Cell 0 holds essentially everything. Cells 2–4 are commented-out scatterplots, and cell 6 is empty. |
| `Student Social Media And Mental Health Impact.csv` | The dataset. 5000 rows, no nulls. |
| `Mental_health_Model.pkl` | The pickled sklearn `Pipeline`, written by the notebook. It is committed, and `main.py` loads it at import time. |
| `main.py` | FastAPI app. `GET /` serves `index.html`. `POST /predict` returns `{"predicted_mental_health_score": float}`. |
| `index.html` | Self-contained UI ("Student Wellbeing Lab"). It posts to `/predict` on the same origin, and falls back to `http://127.0.0.1:8000`. |

## Commands

```
jupyter nbconvert --to notebook --execute --inplace ML_project.ipynb   # retrain, rewrites Mental_health_Model.pkl
python -m uvicorn main:app --reload                                     # serve API + UI at http://127.0.0.1:8000
```

The notebook cells are not independent, so run it top to bottom. FastAPI also serves interactive docs at `/docs`.

## Training pipeline (notebook cell 0)

The flow is EDA, then feature grouping, then a `ColumnTransformer`, then three models compared on one held-out split.

1. **EDA**: describe, null and duplicate checks, a target histogram, a correlation heatmap, IQR outlier counts and skew. These are informational only. Nothing is dropped or clipped.
2. **Country grouping**: `Grouped_country` is built from the 10 most frequent values of `Country`, and everything else becomes `'Other'`. The raw `Country` column is not a feature.
3. **Feature groups**: each group gets its own sub-pipeline in a single `preprocessor`.

   | Group | Columns | Treatment |
   |---|---|---|
   | `skwewd_col` | `Study_Hours` | `log1p`, then `StandardScaler` |
   | `other_numeric_cols` | Age, Avg_Daily_Usage_Hours, Daily_Unlocks, Physical_Activity_Hours, Sleep_Hours_Per_Night | `StandardScaler` |
   | `ordinal_col` | `Stress_Level` | `OrdinalEncoder` with the order Low < Medium < High < Very High |
   | `normal_col` | Gender, Academic_Level, Most_Used_Platform, Purpose_Of_Use, Grouped_country | `OneHotEncoder(handle_unknown='ignore')` |

   To add a feature, put it in the right group list. `feature_col` is built from those lists, so it picks the new column up automatically.
4. **Split and models**: `train_test_split(test_size=0.30, random_state=42)`. Three models are compared: `LinearRegression`, a default `RandomForestRegressor`, and the same forest tuned with `RandomizedSearchCV` (`n_iter=15`, `cv=5`, `scoring='r2'`). Each is a `Pipeline([('preprocessor', ...), (<regressor>)])`. The forest's step name is `'random forest'`, with a space, so tuning parameters use the form `random forest__max_depth`.
5. **Persistence**: `joblib.dump(rf_pipeline, 'Mental_health_Model.pkl')` saves the **default** forest pipeline, not the tuned `random_search.best_estimator_`. To ship the tuned model, change the dumped object.

## Training/serving contract

The API feeds the pickled pipeline a one-row DataFrame, so its columns have to match the training columns exactly. Changes to the model and to `main.py` have to move together.

- `main.py` rebuilds `Grouped_country` itself, from a **hardcoded** `top_countries` list. The notebook computes that list from the data (`value_counts().index[:10]`). If you retrain with different data or logic, update the list in `main.py`. In this dataset the raw value `'Other'` is itself the most common country, so the "top 10" is `'Other'` plus 9 real countries. This is why `'Other'` is in the hardcoded list.
- `InputData` in `main.py` restricts categorical fields with `Literal[...]` types (gender, academic level, platform, purpose, stress level). A new category value in the data has to be added there, and in the `<select>` options in `index.html`.
- `index.html` and `InputData` both define the field names and the valid ranges. Keep the field names identical to the CSV columns.
- `Country` is a free string in the API. It is only used to derive `Grouped_country`, and the raw column is also passed to the pipeline, which ignores it.

## Gotchas

- The `ColumnTransformer` is shared by reference across the three pipelines. Each pipeline refits it, so this is harmless, but don't mutate it between fits.
- In cell 5 the variable is spelled `top_countires` (typo). The `group_countries` function there reads the correctly spelled `top_countries` from cell 0, so that cell only works after cell 0 has run. It duplicates logic from cell 0.
- The pickle is tied to the scikit-learn version that produced it, so unpickling in `main.py` can fail or warn if the installed version differs. Retrain in the same environment that serves the API.
- `main.py` sets CORS to `allow_origins=["*"]` with credentials on. That is fine for local use only.
- Comments in the notebook are in Hinglish (Hindi written in the Latin alphabet), for example "log transformation lagana hai". They describe intent and do not contradict the code.

## Repository root (one level up)

The root also contains files unrelated to this project: `Maths.csv` and `Portuguese.csv` (they are really xlsx files with a `.csv` extension), a `Mental-health-Prediction-MHP-/` directory that is recorded in git as an embedded repo (a gitlink, with no `.gitmodules`), and SSH key files (`privatessh`, `privatessh.pub`, `publicgit`, `publicgit.pub`). The private keys are **tracked in git**, so treat them as exposed and do not read, copy or print them. The repo has no `.gitignore`, which is how `__pycache__/` ended up committed.
