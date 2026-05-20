import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np


def fct_analyse_numeric_column(serie, graphiques=False, types_graph=None):
    """
    Analyse une seule colonne numérique (Series).
    Ajoute les limites haute et basse pour la détection d'outliers.
    Peut afficher plusieurs graphiques : histogramme, barplot, boxplot.
    """
    serie = serie.dropna()
    Q1 = serie.quantile(0.25)
    Q3 = serie.quantile(0.75)
    IQR = Q3 - Q1
    limite_basse = Q1 - 1.5 * IQR
    limite_haute = Q3 + 1.5 * IQR

    stats = {
        "colonne": serie.name,
        "type_exact": str(serie.dtype),
        "nb_valeurs_uniques": serie.nunique(),
        "min": serie.min(),
        "max": serie.max(),
        "moyenne": serie.mean(),
        "mediane": serie.median(),
        "ecart_type": serie.std(),
        "Q1": Q1,
        "Q3": Q3,
        "IQR": IQR,
        "limite_basse": limite_basse,
        "limite_haute": limite_haute,
        "tx_remplissage": 100 * serie.notna().mean(),
        "nb_na": serie.isna().sum()
    }

    # Graphiques optionnels
    if graphiques and types_graph is not None:
        for graph in types_graph:
            plt.figure(figsize=(6,4))
            if graph == "histogramme":
                sns.histplot(serie, bins=20, kde=True)
                plt.title(f"Histogramme de {serie.name}")
            elif graph == "barplot":
                sns.countplot(x=serie)
                plt.title(f"Barplot de {serie.name}")
            elif graph == "boxplot":
                sns.boxplot(x=serie)
                plt.title(f"Boxplot de {serie.name}")
            plt.xlabel(serie.name)
            plt.ylabel("Fréquence")
            plt.show()

    return pd.DataFrame([stats])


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