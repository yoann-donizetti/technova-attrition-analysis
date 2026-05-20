import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
def fct_target_feature(df: pd.DataFrame, target_col: str, drop_cols: list = None):
    """
    Sépare la target et renvoie trois DataFrames distincts
    selon le type des features (numérique, booléen, objet).
    
    Paramètres
    ----------
    df : pd.DataFrame
        Le dataset complet.
    target_col : str
        Le nom de la colonne cible.
    drop_cols : list, optionnel
        Colonnes à exclure des features (ex: id).
    
    Retour
    ------
    features_num : pd.DataFrame
        Features numériques.
    features_bool : pd.DataFrame
        Features booléennes.
    features_obj : pd.DataFrame
        Features catégorielles (objet).
    target : pd.Series
        La colonne cible.
    """
    if drop_cols is None:
        drop_cols = []
    
    # Retirer target + colonnes inutiles
    cols_to_drop = [target_col] + drop_cols
    features = df.drop(columns=cols_to_drop)
    target = df[target_col]
    
    # Séparer par type
    features_num = features.select_dtypes(include=["int64", "float64"])
    features_bool = features.select_dtypes(include=["bool"])
    features_obj = features.select_dtypes(include=["object"])
    print("Nombres lignes :",features_num.shape[0])
    print("colonnes numériques :",features_num.shape[1])
    print("colonnes bool :",features_bool.shape[1])
    print("colonnes obj :",features_obj.shape[1])

    return features_num, features_bool, features_obj, target
