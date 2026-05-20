import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def fct_analyse_bool(df, col_categorie, col_binaire="a_quitte_l_entreprise", plot=True):
    """
    Calcule les effectifs et pourcentages d'une variable binaire (ex: départ) 
    par modalité d'une colonne catégorielle, et génère des visualisations.
    
    Paramètres
    ----------
    df : pd.DataFrame
        Jeu de données
    col_categorie : str
        Colonne catégorielle à analyser (ex: "poste", "departement", "genre")
    col_binaire : str, default="a_quitte_l_entreprise"
        Colonne binaire indiquant l'état (True/False)
    plot : bool, default=True
        Si True, génère barplot + pie charts
    
    Retour
    ------
    pd.DataFrame
        Tableau avec count, pourcentage et total par modalité
    """
    # Comptage par catégorie et statut
    counts = df.groupby([col_categorie, col_binaire]).size().reset_index(name="count")
    
    # Total par catégorie
    totals = counts.groupby(col_categorie)["count"].transform("sum")
    
    # Pourcentage
    counts["pct"] = (counts["count"] / totals * 100).round(2)
    
    # Ajout du total par catégorie
    counts["total"] = totals
    
    # Visualisation
    if plot:
        # --- Barplot comparatif ---
        plt.figure(figsize=(10,6))
        sns.barplot(
            data=counts,
            x=col_categorie,
            y="pct",
            hue=col_binaire,
            palette="Set2"
        )
        plt.title(f"Pourcentage de {col_binaire} par {col_categorie}")
        plt.ylabel("Pourcentage (%)")
        plt.xlabel(col_categorie)
        plt.xticks(rotation=45, ha="right")
        plt.legend(title=col_binaire)
        plt.tight_layout()
        plt.show()
        
        # --- Pie charts séparés ---
        for val in counts[col_binaire].unique():
            subset = counts[counts[col_binaire] == val]
            plt.figure(figsize=(6,6))
            plt.pie(
                subset["count"],
                labels=subset[col_categorie],
                autopct="%1.1f%%",
                startangle=90,
                colors=sns.color_palette("Set2", len(subset))
            )
            plt.title(f"Répartition des {col_categorie} (a_quitte={val})")
            plt.tight_layout()
            plt.show()
    
    return counts.sort_values([col_categorie, col_binaire]).reset_index(drop=True)

