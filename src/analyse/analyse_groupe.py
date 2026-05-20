import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt

def fct_analyse_par_groupe(df, col_num, col_cat, graphiques=True, type_graphs=None):
    """
    Analyse une variable numérique par regroupement avec une variable catégorielle.
    
    Paramètres :
    - df : DataFrame
    - col_num : colonne numérique à analyser
    - col_cat : colonne catégorielle pour le regroupement
    - graphiques : bool (True = affiche les graphiques)
    - type_graphs : liste des graphiques à afficher : "boxplot", "barplot", "violin"
    
    Retour :
    - DataFrame avec les statistiques descriptives par groupe
    """
    
    # Statistiques par groupe
    stats = df.groupby(col_cat)[col_num].agg(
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
    
    # Limites outliers par groupe
    stats["limite_basse"] = stats["Q1"] - 1.5 * stats["IQR"]
    stats["limite_haute"] = stats["Q3"] + 1.5 * stats["IQR"]
    
    # Graphiques
    if graphiques and type_graphs:
        for graph in type_graphs:
            plt.figure(figsize=(10,6))
            if graph == "boxplot":
                sns.boxplot(x=col_cat, y=col_num, data=df)
                plt.title(f"Boxplot de {col_num} par {col_cat}")
            elif graph == "barplot":
                sns.barplot(x=col_cat, y=col_num, data=df, estimator=np.mean, errorbar=None)
                plt.title(f"Moyenne de {col_num} par {col_cat}")
            elif graph == "violin":
                sns.violinplot(x=col_cat, y=col_num, data=df, inner="quartile")
                plt.title(f"Violin plot de {col_num} par {col_cat}")
            plt.xticks(rotation=45)
            plt.xlabel(col_cat)
            plt.ylabel(col_num)
            plt.tight_layout()
            plt.show()
    
    return stats
