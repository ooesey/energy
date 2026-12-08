from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import GridSearchCV, KFold, cross_validate, train_test_split


def main():
    base_dir = Path(__file__).resolve().parent
    data_path = base_dir / "data" / "Folds5x2_pp.xlsx"
    columns = ["AT", "V", "AP", "RH", "PE"]

    data = pd.read_excel(data_path, sheet_name=0)[columns]
    print(f"결측 셀 수: {data.isna().sum().sum()}")
    print(f"완전히 동일한 행 수: {data.duplicated().sum()}")

    data = data.dropna().drop_duplicates()
    X = data[["AT", "V", "AP", "RH"]]
    y = data["PE"]
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    cv = KFold(n_splits=5, shuffle=True, random_state=42)
    scoring = {"r2": "r2", "mae": "neg_mean_absolute_error"}
    results = []
    best_estimators = {}

    # 각 트리 모델은 작은 하이퍼파라미터 조합을 비교합니다.
    searches = {
        "Random Forest": (
            RandomForestRegressor(random_state=42),
            {
                "n_estimators": [100],
                "max_depth": [None, 15],
                "min_samples_leaf": [1, 2],
            },
        ),
        "Histogram Gradient Boosting": (
            HistGradientBoostingRegressor(random_state=42),
            {
                "learning_rate": [0.05, 0.1],
                "max_iter": [100, 200],
                "max_leaf_nodes": [15, 31],
            },
        ),
    }

    linear_model = LinearRegression()
    linear_scores = cross_validate(
        linear_model, X_train, y_train, cv=cv, scoring=scoring
    )
    results.append(
        {
            "Model": "Linear Regression",
            "Mean validation R2": linear_scores["test_r2"].mean(),
            "Mean validation MAE (MW)": -linear_scores["test_mae"].mean(),
        }
    )
    best_estimators["Linear Regression"] = linear_model

    for name, (estimator, params) in searches.items():
        search = GridSearchCV(
            estimator,
            params,
            cv=cv,
            scoring=scoring,
            refit="r2",
            n_jobs=-1,
        )
        search.fit(X_train, y_train)
        results.append(
            {
                "Model": name,
                "Mean validation R2": search.best_score_,
                "Mean validation MAE (MW)": -search.cv_results_["mean_test_mae"][
                    search.best_index_
                ],
            }
        )
        best_estimators[name] = search.best_estimator_

    scores = pd.DataFrame(results).sort_values(
        "Mean validation R2", ascending=False
    )
    print("\n교차검증 결과:")
    print(scores.to_string(index=False, float_format=lambda value: f"{value:.4f}"))

    winner = scores.iloc[0]["Model"]
    model = best_estimators[winner]
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    from sklearn.metrics import mean_absolute_error, r2_score

    print(f"\n선택된 모델: {winner}")
    print(f"최종 평가 R2: {r2_score(y_test, predictions):.4f}")
    print(f"최종 평가 MAE (MW): {mean_absolute_error(y_test, predictions):.4f}")

    model_path = base_dir / "energy_model.joblib"
    joblib.dump(model, model_path)
    print(f"모델 저장 위치: {model_path}")


if __name__ == "__main__":
    main()
