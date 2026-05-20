import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np



def fct_df_analyse_numeric_columns(df, show_boxplot=True, show_histplot=True):
    """
    Analyse les colonnes numériques d'un DataFrame.
    
    Retourne un tableau récapitulatif avec :
    - nb de valeurs uniques
    - min, max
    - moyenne, médiane, écart-type
    - taux de remplissage (%)
    - nb de NaN
    - type exact de la colonne
    
    Paramètres
    ----------
    df : pandas.DataFrame
        Le DataFrame à analyser.
    show_boxplot : bool, optionnel (default=True)
        Si True, affiche un boxplot individuel pour chaque colonne numérique.
    show_histplot : bool, optionnel (default=True)
        Si True, affiche un histogramme (histplot) individuel pour chaque colonne numérique.
    """
    if len(df) == 0:
        print("⚠️ Le DataFrame est vide, aucune analyse possible.")
        return pd.DataFrame()

    numeric_cols = df.select_dtypes(include=['number']).columns.tolist()
    summary_list = []

    for c in numeric_cols:
        col = df[c].dropna()
        nb_na = df[c].isna().sum()
        tx_remplissage = (df[c].notna().sum() / len(df)) * 100

        summary_list.append({
            "colonne": c,
            "type_exact": str(df[c].dtype),
            "nb_valeurs_uniques": df[c].nunique(),
            "min": col.min() if not col.empty else None,
            "max": col.max() if not col.empty else None,
            "moyenne": round(col.mean(), 2) if not col.empty else None,
            "mediane": round(col.median(), 2) if not col.empty else None,
            "ecart_type": round(col.std(), 2) if not col.empty else None,
            "tx_remplissage": round(tx_remplissage, 2),
            "nb_na": nb_na
        })

        # Affichage conditionnel des boxplots
        if show_boxplot and not col.empty:
            plt.figure(figsize=(6, 4))
            sns.boxplot(y=col, color="skyblue")
            plt.title(f"Boxplot de la colonne '{c}'")
            plt.ylabel(c)
            plt.tight_layout()
            plt.show()

        # Affichage conditionnel des histplots
        if show_histplot and not col.empty:
            plt.figure(figsize=(6, 4))
            sns.histplot(col, bins=50, kde=True, color="salmon")
            plt.title(f"Histogramme de la colonne '{c}'")
            plt.xlabel(c)
            plt.ylabel("Fréquence")
            plt.tight_layout()
            plt.show()

    summary_df = pd.DataFrame(summary_list)
    return summary_df
