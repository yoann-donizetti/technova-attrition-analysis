import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

def fct_paires_correlation_forte(df: pd.DataFrame, seuil: float = 0.7, methode: str = "pearson", afficher_heatmap: bool = True):
    """
    Extrait les couples de variables fortement corrélées dans un DataFrame.
    
    Paramètres
    ----------
    df : pd.DataFrame
        Le dataset (numérique uniquement ou filtré).
    seuil : float
        Seuil de corrélation à partir duquel on garde les couples.
    methode : str
        Méthode de corrélation ('pearson', 'spearman', etc.).
    afficher_heatmap : bool
        Si True, affiche la heatmap des corrélations.
    
    Retour
    ------
    corr_df : pd.DataFrame
        Tableau avec colonnes ['Variable gauche', 'Variable droite', 'Corrélation'].
    """
    # Calcul de la matrice de corrélation
    matrice_corr = df.corr(method=methode)
    
    if afficher_heatmap:
        plt.figure(figsize=(12,8))
        sns.heatmap(matrice_corr, annot=True, fmt=".2f", cmap="coolwarm", center=0)
        plt.title(f"Corrélation {methode.capitalize()} entre indicateurs")
        plt.show()
    
    # Masque pour ne garder que la moitié supérieure
    masque = np.triu(np.ones_like(matrice_corr, dtype=bool), k=1)
    corr_pairs = matrice_corr.where(masque)
    
    # Conversion en DataFrame
    corr_df = corr_pairs.stack().reset_index()
    corr_df.columns = ["Variable gauche", "Variable droite", "Corrélation"]
    
    # Filtrer selon le seuil
    corr_df = corr_df[corr_df["Corrélation"].abs() >= seuil]
    
    # Trier par corrélation décroissante
    corr_df = corr_df.sort_values(by="Corrélation", ascending=False).reset_index(drop=True)
    
    return corr_df