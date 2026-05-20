import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def fct_analyse_object_column(col, top_n=None, show_plot=True):
    """
    Analyse la distribution d'une colonne de type object (catégorielle) d'un DataFrame.

    Calcule les occurrences et pourcentages de chaque modalité, affiche éventuellement un barplot,
    et retourne un DataFrame récapitulatif.

    Paramètres
    ----------
    col : pd.Series
        Colonne à analyser (type object ou catégorie).
    top_n : int, optionnel
        Si spécifié, limite l'affichage et le tableau aux top_n modalités les plus fréquentes.
    show_plot : bool, optionnel (par défaut True)
        Si True, affiche un barplot de la distribution.

    Retour
    ------
    pd.DataFrame
        Tableau contenant pour chaque modalité : valeur, occurrences et pourcentage.
    """
    if col.empty:
        print("Colonne vide")
        return pd.DataFrame()

    counts = col.fillna("NA").value_counts(dropna=False)
    percents = (counts / len(col) * 100).round(2)

    summary_df = pd.DataFrame({
        "valeur": counts.index,
        "occurrences": counts.values,
        "pourcentage": percents.values
    })

    if top_n:
        summary_df = summary_df.head(top_n)

    if show_plot:
        plt.figure(figsize=(15, 6))
        ax = sns.barplot(
            data=summary_df,
            x="pourcentage",
            y="valeur",
            hue="valeur",
            palette="viridis",
            legend=False
        )
        plt.title(f"Distribution (%) - {col.name}")
        plt.xlabel("Pourcentage")
        plt.ylabel("Valeur")

        # Ajouter les labels directement sur les barres
       # Annoter toutes les barres, pas juste le premier container
        for container in ax.containers:
            ax.bar_label(container, fmt="%.2f%%", label_type="edge", padding=3)

        plt.tight_layout()
        plt.show()

    return summary_df
