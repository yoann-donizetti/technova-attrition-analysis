from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, confusion_matrix, classification_report, make_scorer
)
from sklearn.model_selection import cross_validate
from sklearn.base import clone
from catboost import CatBoostClassifier
import numpy as np
import pandas as pd
import warnings
from sklearn.exceptions import UndefinedMetricWarning

# Silence warnings parasites
warnings.filterwarnings("ignore", category=UndefinedMetricWarning)
warnings.filterwarnings("ignore", category=UserWarning)
warnings.filterwarnings("ignore", category=FutureWarning)
warnings.filterwarnings("ignore", category=RuntimeWarning)


def evaluate_models(
    models,
    X_train, y_train,
    X_test, y_test,
    cv,
    beta=2,
    scoring=None,
    show_details=False,
    cat_features=None
):
    """
    Évalue plusieurs modèles de classification avec :
    - entraînement final
    - cross-validation
    - métriques orientées métier (Fbeta)
    """

    results = []
    reports = {}
    cms = {}

    # ─────────────────────────────────────────────
    # 1. Définition des métriques de CV
    # ─────────────────────────────────────────────
    if scoring is None:
        scoring = {
            "f1": "f1",
            "precision": "precision",
            "recall": "recall",
            f"f{beta}": make_scorer(fbeta_score, beta=beta)
        }

    # ─────────────────────────────────────────────
    # 2. Boucle sur les modèles
    # ─────────────────────────────────────────────
    for model_name, base_model in models.items():


        # ─────────────────────────
        # 2.1 Entraînement final
        # ─────────────────────────
        model = clone(base_model)

        if isinstance(model, CatBoostClassifier):
            model.set_params(verbose=False)  # 🔕 silence total
            model.fit(
                X_train,
                y_train,
                cat_features=cat_features,
                eval_set=(X_test, y_test)
            )
        else:
            model.fit(X_train, y_train)

        # ─────────────────────────
        # 2.2 Prédictions
        # ─────────────────────────
        y_pred_train = model.predict(X_train)
        y_pred_test  = model.predict(X_test)

        # ─────────────────────────
        # 2.3 Métrique train (diagnostic)
        # ─────────────────────────
        train_fbeta = fbeta_score(
            y_train, y_pred_train,
            beta=beta, zero_division=0
        )

        # ─────────────────────────
        # 2.4 Cross-validation
        # ─────────────────────────
        try:
            model_cv = clone(base_model)

            if isinstance(model_cv, CatBoostClassifier):
                model_cv.set_params(
                    verbose=False,          #  silence total
                    cat_features=cat_features
                )

            cv_results = cross_validate(
                model_cv,
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True
            )

            cv_summary = {
                metric: {
                    "train_mean": np.mean(cv_results[f"train_{metric}"]),
                    "train_std":  np.std(cv_results[f"train_{metric}"]),
                    "test_mean":  np.mean(cv_results[f"test_{metric}"]),
                    "test_std":   np.std(cv_results[f"test_{metric}"]),
                }
                for metric in scoring
            }

        except Exception as e:
            print(f" CV failed for {model_name}: {e}")

            cv_summary = {
                metric: {
                    "train_mean": np.nan,
                    "train_std": np.nan,
                    "test_mean": np.nan,
                    "test_std": np.nan,
                }
                for metric in scoring
            }

        # ─────────────────────────
        # 2.5 Matrice de confusion
        # ─────────────────────────
        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_test).ravel()

        # ─────────────────────────
        # 2.6 Ligne de résultats
        # ─────────────────────────
        results.append({
            "Model": model_name,
            f"Train F{beta}": round(train_fbeta, 2),

            **{f"CV Train {m.upper()} Mean": round(cv_summary[m]["train_mean"], 3) for m in scoring},
            **{f"CV Train {m.upper()} Std":  round(cv_summary[m]["train_std"], 3)  for m in scoring},
            **{f"CV Test {m.upper()} Mean":  round(cv_summary[m]["test_mean"], 3)  for m in scoring},
            **{f"CV Test {m.upper()} Std":   round(cv_summary[m]["test_std"], 3)   for m in scoring},

            "Test Accuracy": round(accuracy_score(y_test, y_pred_test), 2),
            "Test Precision": round(precision_score(y_test, y_pred_test, zero_division=0), 2),
            "Test Recall": round(recall_score(y_test, y_pred_test, zero_division=0), 2),
            f"Test F{beta}": round(
                fbeta_score(y_test, y_pred_test, beta=beta, zero_division=0), 2
            ),

            "TN": tn, "FP": fp, "FN": fn, "TP": tp
        })

        # ─────────────────────────
        # 2.7 Reports & matrices
        # ─────────────────────────
        reports[model_name] = classification_report(
            y_test, y_pred_test, zero_division=0
        )
        cms[model_name] = np.array([[tn, fp], [fn, tp]])

        if show_details:
            print(reports[model_name])
            print("Confusion Matrix:\n", cms[model_name])

    return pd.DataFrame(results), reports, cms