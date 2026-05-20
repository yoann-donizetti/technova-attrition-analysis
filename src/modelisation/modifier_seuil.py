import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.base import clone
from sklearn.model_selection import cross_val_predict, cross_validate
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    fbeta_score, confusion_matrix, make_scorer, precision_recall_curve
)

from catboost import CatBoostClassifier


def evaluate_models_optimal_threshold(
    models,
    X_train, y_train,
    X_test, y_test,
    cv,
    beta=2,
    cat_features=None,
    plot_curves=True
):
    """
    Évalue plusieurs modèles de classification en optimisant le seuil de décision à partir de la courbe précision-rappel.

    Pour chaque modèle, la fonction :
    - Calcule les probabilités OOF (out-of-fold) sur le train
    - Détermine le seuil optimal via la courbe précision-rappel (PR) pour maximiser le F-beta
    - Affiche les courbes PR, F-beta vs seuil, et FN/FP si demandé
    - Refit le modèle sur tout le train avec le seuil optimal
    - Évalue sur le test avec ce seuil optimal
    - Effectue une validation croisée classique pour benchmarker indépendamment du seuil
    - Retourne un DataFrame récapitulatif des scores et seuils optimaux

    Paramètres
    ----------
    models : dict
        Dictionnaire {nom_modèle: instance_modèle} à évaluer.
    X_train, y_train : array-like ou pd.DataFrame/Series
        Données d'entraînement.
    X_test, y_test : array-like ou pd.DataFrame/Series
        Données de test.
    cv : int, générateur de validation croisée ou itérable
        Stratégie de validation croisée (ex : KFold, StratifiedKFold, etc.).
    beta : float, optionnel
        Valeur de beta pour la métrique F-beta (par défaut 2).
    cat_features : list, optionnel
        Liste des colonnes catégorielles pour CatBoost.
    plot_curves : bool, optionnel
        Si True, affiche les courbes PR, F-beta et FN/FP.

    Retour
    ------
    pd.DataFrame
        Tableau récapitulatif des scores, seuils optimaux et métriques pour chaque modèle.
    """

    f_col = f"F{beta}"

    scoring = {
        "f1": "f1",
        "recall": "recall",
        f"f{beta}": make_scorer(fbeta_score, beta=beta)
    }

    results = []

    for name, base_model in models.items():

        # -------------------------
        # 1) OOF probas sur TRAIN
        # -------------------------
        model_cv = clone(base_model)

        if isinstance(model_cv, CatBoostClassifier):
            model_cv.set_params(verbose=False)
            if cat_features is not None:
                model_cv.set_params(cat_features=cat_features)

        oof_proba = cross_val_predict(
            model_cv,
            X_train,
            y_train,
            cv=cv,
            method="predict_proba",
            n_jobs=-1
        )[:, 1]

        # -------------------------
        # 2) Courbe PR -> seuil optimal
        # -------------------------
        precision, recall, thresholds = precision_recall_curve(y_train, oof_proba)
        thresholds = np.append(thresholds, 1.0)

        fbeta_vals = (1 + beta**2) * (precision * recall) / (beta**2 * precision + recall + 1e-12)

        df_pr = pd.DataFrame({
            "threshold": thresholds,
            "precision": precision,
            "recall": recall,
            f_col: fbeta_vals
        })

        best_idx = df_pr[f_col].idxmax()
        best_threshold = float(df_pr.loc[best_idx, "threshold"])
        best_fbeta_oof = float(df_pr.loc[best_idx, f_col])

        # -------------------------
        # 3) Courbes PR + Fβ + FN/FP
        # -------------------------
        if plot_curves:

            # Courbe PR
            plt.figure(figsize=(10,6))
            plt.plot(df_pr["recall"], df_pr["precision"], label="Courbe PR", color="blue")
            plt.xlabel("Recall")
            plt.ylabel("Precision")
            plt.title(f"Courbe Précision-Rappel – {name}")
            plt.grid(True)
            plt.legend()
            plt.show()

            # Courbe Fβ vs seuil
            plt.figure(figsize=(10,6))
            plt.plot(df_pr["threshold"], df_pr[f_col], label=f"{f_col}", color="green")
            plt.axvline(best_threshold, color="red", linestyle="--",
                        label=f"Seuil optimal = {best_threshold:.3f}")
            plt.xlabel("Seuil")
            plt.ylabel(f_col)
            plt.title(f"{f_col} en fonction du seuil – {name}")
            plt.grid(True)
            plt.legend()
            plt.show()

            # Courbe FN / FP
            fn_list, fp_list = [], []
            for t in df_pr["threshold"]:
                y_pred_tmp = (oof_proba >= t).astype(int)
                tn, fp, fn, tp = confusion_matrix(y_train, y_pred_tmp).ravel()
                fn_list.append(fn)
                fp_list.append(fp)

            plt.figure(figsize=(10,6))
            plt.plot(df_pr["threshold"], fn_list, label="FN", color="red")
            plt.plot(df_pr["threshold"], fp_list, label="FP", color="blue")
            plt.axvline(best_threshold, color="green", linestyle="--",
                        label=f"Seuil optimal = {best_threshold:.3f}")
            plt.xlabel("Seuil")
            plt.ylabel("Nombre d'erreurs")
            plt.title(f"Courbe FN / FP – {name}")
            plt.grid(True)
            plt.legend()
            plt.show()

        # -------------------------
        # 4) Fit final sur tout TRAIN
        # -------------------------
        final_model = clone(base_model)

        if isinstance(final_model, CatBoostClassifier):
            final_model.set_params(verbose=False)
            final_model.fit(X_train, y_train, cat_features=cat_features)
        else:
            final_model.fit(X_train, y_train)

        # -------------------------
        # 5) Test avec seuil optimal PR
        # -------------------------
        y_scores_test = final_model.predict_proba(X_test)[:, 1]
        y_pred_opt = (y_scores_test >= best_threshold).astype(int)

        tn, fp, fn, tp = confusion_matrix(y_test, y_pred_opt).ravel()

        # -------------------------
        # 6) CV benchmark indépendant du seuil
        # -------------------------
        fit_params = None
        if isinstance(base_model, CatBoostClassifier) and cat_features is not None:
            fit_params = {"cat_features": cat_features}

        try:
            cv_results = cross_validate(
                clone(base_model),
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                fit_params=fit_params
            )
        except TypeError:
            cv_results = cross_validate(
                clone(base_model),
                X_train,
                y_train,
                cv=cv,
                scoring=scoring,
                return_train_score=True,
                params=fit_params
            )

        results.append({
            "Model": name,
            "Beta": beta,
            "Best Threshold (PR curve)": round(best_threshold, 3),
            f"Best {f_col} (OOF train)": round(best_fbeta_oof, 3),

            "Test Accuracy": round(accuracy_score(y_test, y_pred_opt), 2),
            "Test Precision": round(precision_score(y_test, y_pred_opt, zero_division=0), 2),
            "Test Recall": round(recall_score(y_test, y_pred_opt, zero_division=0), 2),
            "Test F1": round(f1_score(y_test, y_pred_opt, zero_division=0), 2),
            f"Test {f_col}": round(fbeta_score(y_test, y_pred_opt, beta=beta, zero_division=0), 2),

            "TN": tn, "FP": fp, "FN": fn, "TP": tp,

            "CV F1 Mean": round(float(np.mean(cv_results["test_f1"])), 3),
            "CV Recall Mean": round(float(np.mean(cv_results["test_recall"])), 3),
            f"CV {f_col} Mean": round(float(np.mean(cv_results[f"test_f{beta}"])), 3),
        })

    return pd.DataFrame(results)