import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns


# Afficher les dimensions d'un data frame
def fct_dimension_df(df: pd.DataFrame, nom=None) -> None:
    """
    Affiche les dimensions d'un DataFrame, avec option pour afficher son nom.

    Parametres
    ----------
    pd.DataFrame
        Le DataFrame à traiter
    nom
        Le nom de la Table (facultatif)
    """
    n_lignes, n_colonnes = df.shape
    
    if nom is not None:
        print(f"Nom du DataFrame    : {nom}")
        print(f"Nombre de lignes    : {n_lignes}")
        print(f"Nombre de colonnes  : {n_colonnes}")
