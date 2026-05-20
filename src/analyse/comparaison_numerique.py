import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def fct_compare_numeric_by_categories(df, numeric_col, category_cols, show_plot=True):
    
    """
    Compare une variable numérique selon une ou plusieurs variables catégorielles.
    
    Arguments :
    - df : DataFrame
    - numeric_col : str, nom de la colonne numérique (ex. "age")
    - category_cols : list[str], liste des colonnes catégorielles (ex. ["a_quitte_l_entreprise", "poste"])
    - show_plot : bool, afficher les graphiques
    
    Retour :
    - summary_df : DataFrame avec statistiques descriptives
    """
    
    # Vérification
    if numeric_col not in df.columns:
        raise ValueError(f"{numeric_col} n'existe pas dans le DataFrame")
    for col in category_cols:
        if col not in df.columns:
            raise ValueError(f"{col} n'existe pas dans le DataFrame")
    
    # Groupement
    group = df.groupby(category_cols)[numeric_col]
    summary_df = group.agg(
        count="count",
        min="min",
        max="max",
        mean="mean",
        median="median",
        std="std",
        Q1=lambda x: x.quantile(0.25),
        Q3=lambda x: x.quantile(0.75),
        IQR=lambda x: x.quantile(0.75) - x.quantile(0.25)
    ).reset_index()
    
    if show_plot:
        # Boxplot
        plt.figure(figsize=(12,6))
        sns.boxplot(
            data=df,
            x=category_cols[-1],   # dernière variable catégorielle en x
            y=numeric_col,
            hue=category_cols[0] if len(category_cols) > 1 else None,
            palette="Set2"
        )
        plt.title(f"Distribution de {numeric_col} selon {', '.join(category_cols)}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
        
        # Barplot des moyennes
        plt.figure(figsize=(12,6))
        sns.barplot(
            data=df,
            x=category_cols[-1],
            y=numeric_col,
            hue=category_cols[0] if len(category_cols) > 1 else None,
            errorbar=None,
            palette="Set2"
        )
        plt.title(f"{numeric_col} moyen selon {', '.join(category_cols)}")
        plt.xticks(rotation=45, ha="right")
        plt.tight_layout()
        plt.show()
    
    return summary_df