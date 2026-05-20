import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np

def fct_df_analyse_object_columns(df, top_n=5, show_top=True, show_plot=True, show_fill_plot=True):
    """
    Analyse les colonnes de type object dans un DataFrame.
    
    Retourne un tableau récapitulatif avec :
    - nb de valeurs uniques
    - valeur la plus fréquente
    - occurrences
    - pourcentage de la valeur la plus fréquente
    - taux de remplissage de la colonne
    
    Paramètres
    ----------
    df : pandas.DataFrame
        Le DataFrame à analyser.
    top_n : int, optionnel (default=5)
        Nombre de modalités les plus fréquentes à afficher par colonne.
    show_top : bool, optionnel (default=True)
        Si True, affiche le top_n des modalités par colonne.
    show_plot : bool, optionnel (default=True)
        Si True, affiche un barplot du nombre de valeurs uniques par colonne.
    show_fill_plot : bool, optionnel (default=True)
        Si True, affiche un barplot du taux de remplissage par colonne.
    """
    if len(df) == 0:
        print("⚠️ Le DataFrame est vide, aucune analyse possible.")
        return pd.DataFrame()

    object_cols = df.select_dtypes(include=['object']).columns.tolist()
    summary_list = []

    for c in object_cols:
        counts = df[c].value_counts()

        if counts.empty:
            top_value, top_count, top_percent = None, 0, 0
        else:
            top_value = counts.index[0]
            top_count = counts.iloc[0]
            top_percent = (top_count / len(df)) * 100

        # taux de remplissage
        tx_remplissage = (df[c].notna().sum() / len(df)) * 100
        nb_na=df[c].isna().sum()

        summary_list.append({
            "colonne": c,
            "nb_valeurs_uniques": df[c].nunique(),
            "valeur_plus_frequente": top_value,
            "occurrences": top_count,
            "pourcentage": round(top_percent, 2),
            "tx_remplissage": round(tx_remplissage, 2),
            "nb_na" : nb_na
        })

        # affichage conditionnel du top_n
        if show_top:
            print(f"\nTop {top_n} valeurs pour '{c}':")
            summary = pd.DataFrame({
                "count": counts.head(top_n),
                "percent": (counts.head(top_n) / len(df) * 100).round(2)
            })
            print(summary)

    summary_df = pd.DataFrame(summary_list)

    # Graphique du nombre de valeurs uniques
    if show_plot and not summary_df.empty:
        unique_counts = df[object_cols].nunique().sort_values(ascending=False)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=unique_counts.index, y=unique_counts.values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Nombre de valeurs uniques")
        plt.title("Nombre de valeurs uniques par colonne object")
        plt.tight_layout()
        plt.show()

    # Graphique du taux de remplissage
    if show_fill_plot and not summary_df.empty:
        fill_rates = (df[object_cols].notna().sum() / len(df) * 100).sort_values(ascending=False)
        plt.figure(figsize=(10, 6))
        sns.barplot(x=fill_rates.index, y=fill_rates.values)
        plt.xticks(rotation=45, ha="right")
        plt.ylabel("Taux de remplissage (%)")
        plt.title("Taux de remplissage par colonne object")
        plt.ylim(0, 100)
        plt.tight_layout()
        plt.show()

    return summary_df