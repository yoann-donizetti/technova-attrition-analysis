import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def fct_analyse_boolean_column(col, show_plot=True):
    """
    Analyse d'une colonne booléenne :
    - Comptage des True/False (ou 0/1)
    - Pourcentages
    - Graphique en pie chart optionnel
    """

    if col.empty:
        print("Colonne vide")
        return pd.DataFrame()

    # Normalisation : convertir en booléen si possible
    col_bool = col.astype("bool")

    counts = col_bool.value_counts(dropna=False)
    percents = (counts / len(col_bool) * 100).round(2)

    summary_df = pd.DataFrame({
        "valeur": counts.index.astype(str),
        "occurrences": counts.values,
        "pourcentage": percents.values
    })

    if show_plot:
        plt.figure(figsize=(5, 5))
        plt.pie(
            summary_df["occurrences"],
            labels=summary_df["valeur"],
            autopct="%1.2f%%",
            startangle=90,
            colors=["lightgreen", "lightcoral"]
        )
        plt.title(f"Répartition booléenne - {col.name}")
        plt.tight_layout()
        plt.show()

    return summary_df