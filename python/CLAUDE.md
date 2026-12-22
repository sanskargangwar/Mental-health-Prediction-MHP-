# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Overview

A small scikit-learn regression project that predicts `Mental_Health_Score` from student social-media usage and lifestyle features. There is no package, build system, test suite, linter or git history. The whole project is three files:

- `ML_project.ipynb`: all the real work. It has 7 cells, and cell 0 holds essentially everything.
- `Student Social Media And Mental Health Impact.csv`: the dataset, 5000 rows. It has no nulls and is read with a relative path.
- `main.py`: empty. Don't assume it is an entry point.

## Running

Run the notebook from this directory, because the CSV is read with a relative path (`pd.read_csv('Student Social Media And Mental Health Impact.csv')`) and the model is written to the current directory. Dependencies are not pinned. The notebook imports numpy, pandas, matplotlib, seaborn, scikit-learn and joblib.

```
jupyter nbconvert --to notebook --execute --inplace ML_project.ipynb   # run all cells
```

The cells are not independent. The later cells rely on state from cell 0, so run the notebook top to bottom.

## Pipeline architecture (cell 0)

The flow is EDA, then feature grouping, then a `ColumnTransformer`, then three models compared on one held-out split.

1. **EDA**: describe, null and duplicate checks, a target histogram, a correlation heatmap, IQR outlier counts and skew. These calls are informational only. Nothing is dropped or clipped.
2. **Country grouping**: `Grouped_country` keeps the 10 most frequent countries and maps all others to `'Other'`. It is added to `df` as a new column. The raw `Country` column is not a feature.
3. **Feature groups**: each group gets its own sub-pipeline in a single `preprocessor`.

   | Group | Columns | Treatment |
   |---|---|---|
   | `skwewd_col` | `Study_Hours` | `log1p`, then `StandardScaler` |
   | `other_numeric_cols` | Age, Avg_Daily_Usage_Hours, Daily_Unlocks, Physical_Activity_Hours, Sleep_Hours_Per_Night | `StandardScaler` |
   | `ordinal_col` | `Stress_Level` | `OrdinalEncoder` with the order Low < Medium < High < Very High |
   | `normal_col` | Gender, Academic_Level, Most_Used_Platform, Purpose_Of_Use, Grouped_country | `OneHotEncoder(handle_unknown='ignore')` |

   To add a feature, put it in the right group list. `feature_col` is built from those lists, so it picks the new column up automatically.
4. **Split and models**: `train_test_split(test_size=0.30, random_state=42)`. Three models are compared:
   - `LinearRegression`.
   - `RandomForestRegressor`, defaults, `random_state=42`.
   - The same forest tuned with `RandomizedSearchCV` (`n_iter=15`, `cv=5`, `scoring='r2'`, `n_jobs=-1`).

   Each model is a `Pipeline([('preprocessor', ...), (<regressor>)])`. The step name of the forest is `'random forest'`, with a space, so tuning parameters use the form `random forest__max_depth`.
5. **Results**: R², training R², MAE and RMSE are collected in a `results` DataFrame.
6. **Persistence**: `joblib.dump(rf_pipeline, 'Mental_health_Model.pkl')` saves the **default** forest pipeline, not `rf_best_pipeline` / `random_search.best_estimator_`. The pickle is not committed, and its pipeline includes the preprocessor. To ship the tuned model, change the dumped object.

## Gotchas

- The `ColumnTransformer` is shared by reference across the pipelines. It is refit when each pipeline is fitted, so this is harmless in practice, but don't mutate it between fits.
- In cell 5 the variable is spelled `top_countires` (typo). The `group_countries` function there reads the correctly spelled `top_countries` from cell 0, so the cell only works after cell 0 has run. It duplicates logic that already exists in cell 0.
- Cells 2–4 are commented-out scatterplots, and cells 1 and 6 are empty.
- Comments in the notebook are in Hinglish (Hindi written in the Latin alphabet), for example "log transformation lagana hai". They are notes on intent and do not describe behavior that differs from the code.
