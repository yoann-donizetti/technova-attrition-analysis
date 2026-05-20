from sklearn.model_selection import cross_validate
from sklearn.metrics import make_scorer, fbeta_score
from catboost import CatBoostClassifier

def perform_cross_validation(

    X,
    y,
    model,
    cross_val_type,
    scoring_metrics=None,
    beta=1.5,                 #  ajouté
    return_estimator=False,
    groups=None,
    cat_features=None
):
    
    """
    Effectue une validation croisée sur un modèle de classification, avec gestion des métriques personnalisées et du support CatBoost.

    Cette fonction applique cross_validate de scikit-learn sur un estimateur, en prenant en charge :
    - le choix dynamique de la métrique (par défaut F-beta)
    - la compatibilité CatBoost (cat_features, suppression du verbose)
    - l'affichage des scores moyens et écarts-types pour chaque métrique

    Paramètres
    ----------
    X : array-like ou pd.DataFrame
        Variables explicatives.
    y : array-like ou pd.Series
        Variable cible.
    model : estimateur scikit-learn ou CatBoostClassifier
        Modèle à évaluer.
    cross_val_type : int, générateur de validation croisée ou itérable
        Stratégie de validation croisée (ex : KFold, StratifiedKFold, etc.).
    scoring_metrics : dict, optionnel
        Dictionnaire de métriques scikit-learn (clé = nom, valeur = scorer). Si None, F-beta utilisé.
    beta : float, optionnel
        Valeur de beta pour la métrique F-beta (par défaut 1.5).
    return_estimator : bool, optionnel
        Si True, retourne aussi les estimateurs entraînés.
    groups : array-like, optionnel
        Groupes pour la CV (utile pour GroupKFold, etc.).
    cat_features : list, optionnel
        Liste des colonnes catégorielles pour CatBoost.

    Retour
    ------
    dict
        Résultat de cross_validate (scores d'entraînement et de test pour chaque métrique, etc.).
    """

    #  Scoring par défaut aligné avec beta
    if scoring_metrics is None:
        scoring_metrics = {f"f{beta}": make_scorer(fbeta_score, beta=beta)}

    #  Normalisation : si on te passe un dict vide, on remet la métrique
    if len(scoring_metrics) == 0:
        scoring_metrics = {f"f{beta}": make_scorer(fbeta_score, beta=beta)}

    #  CatBoost : injecter cat_features + couper verbose
    if isinstance(model, CatBoostClassifier):
        model_cv = model.copy()
        model_cv.set_params(verbose=False)
        if cat_features is not None:
            model_cv.set_params(cat_features=cat_features)
    else:
        model_cv = model

    scores = cross_validate(
        model_cv,
        X,
        y,
        cv=cross_val_type,
        return_train_score=True,
        return_estimator=return_estimator,
        scoring=scoring_metrics,
        groups=groups,
    )

    #  Affichage
    for metric in scoring_metrics.keys():
        print(f"\n--- {metric.upper()} ---")
        print(f"Train Mean: {scores['train_'+metric].mean():.4f}")
        print(f"Train Std : {scores['train_'+metric].std():.4f}")
        print(f"Test  Mean: {scores['test_'+metric].mean():.4f}")
        print(f"Test  Std : {scores['test_'+metric].std():.4f}")

    return scores