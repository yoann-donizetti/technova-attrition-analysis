import pandas as pd
import numpy as np
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.preprocessing import OneHotEncoder

class CustomEncoder(BaseEstimator, TransformerMixin):
    """
    CustomEncoder
    Un transformeur personnalisé pour encoder différents types de variables dans un jeu de données.
    Cet encodeur gère trois types de colonnes :
    - Colonnes booléennes : converties en entiers (0/1)
    - Colonnes numériques : laissées inchangées
    - Colonnes catégorielles : encodées en one-hot
    Le transformeur suit l'interface BaseEstimator et TransformerMixin de scikit-learn,
    ce qui le rend compatible avec les pipelines scikit-learn.

    Attributs
    ---------
    bool_cols : list, optionnel
        Liste des noms de colonnes booléennes à convertir en entiers.
        Par défaut, liste vide.
    cat_onehot_cols : list, optionnel
        Liste des noms de colonnes catégorielles à encoder en one-hot.
        Par défaut, liste vide.
    num_cols : list, optionnel
        Liste des noms de colonnes numériques à laisser inchangées.
        Par défaut, liste vide.
    bool_cols_ : list
        Colonnes booléennes retenues après l'apprentissage (fit).
    cat_onehot_cols_ : list
        Colonnes catégorielles retenues après l'apprentissage (fit).
    num_cols_ : list
        Colonnes numériques retenues après l'apprentissage (fit).
    ohe_ : OneHotEncoder
        Instance de OneHotEncoder entraînée pour les colonnes catégorielles.
    feature_names_ : list
        Noms finaux des variables après transformation.

    Méthodes
    --------
    fit(X, y=None)
        Apprend l'encodeur sur les données.
    transform(X)
        Transforme les données d'entrée en encodant les colonnes booléennes, numériques et catégorielles.
    fit_transform(X, y=None)
        Apprend puis transforme les données (hérité de TransformerMixin).
    """
    def __init__(self, bool_cols=None, cat_onehot_cols=None, num_cols=None):
        self.bool_cols = bool_cols or []
        self.cat_onehot_cols = cat_onehot_cols or []
        self.num_cols = num_cols or []

    def fit(self, X, y=None):
        # Stockage des colonnes
        self.bool_cols_ = list(self.bool_cols)
        self.cat_onehot_cols_ = list(self.cat_onehot_cols)
        self.num_cols_ = list(self.num_cols)

        # OneHot
        self.ohe_ = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        if self.cat_onehot_cols_:
            self.ohe_.fit(X[self.cat_onehot_cols_])

        return self

    def transform(self, X):
        parts = []

        # Booléens
        if self.bool_cols_:
            df_bool = X[self.bool_cols_].astype(int)
            parts.append(df_bool)

        # Numériques
        if self.num_cols_:
            df_num = X[self.num_cols_]
            parts.append(df_num)

        # OneHot
        if self.cat_onehot_cols_:
            ohe_data = self.ohe_.transform(X[self.cat_onehot_cols_])
            ohe_df = pd.DataFrame(
                ohe_data,
                columns=self.ohe_.get_feature_names_out(self.cat_onehot_cols_),
                index=X.index
            )
            parts.append(ohe_df)

        # Fusion
        df_final = pd.concat(parts, axis=1)

        # Stockage des colonnes finales (utile pour FI)
        self.feature_names_ = df_final.columns.tolist()

        return df_final