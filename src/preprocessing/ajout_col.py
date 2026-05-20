import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def fct_ajouter_colonnes(df_data: pd.DataFrame, df_features: pd.DataFrame, colonnes: list) -> pd.DataFrame:
    """
    Ajoute des colonnes spécifiques de df_features dans df_data.
    
    Paramètres
    ----------
    df_data : pd.DataFrame
        DataFrame principal contenant les données originales (features + target).
    df_features : pd.DataFrame
        DataFrame contenant les nouvelles features calculées.
    colonnes : list
        Liste des noms de colonnes à ajouter.
    
    Retour
    ------
    df_data : pd.DataFrame
        DataFrame enrichi avec les colonnes spécifiées.
    """
    for col in colonnes:
        if col in df_features.columns:
            df_data[col] = df_features[col]
        else:
            print(f" Attention : la colonne '{col}' n'existe pas dans df_features")
    
    return df_data