import pandas as pd
# Supression colonnes vides
def fct_suppression_col_vide(df: pd.DataFrame, seuil: float = 100, inplace: bool = True) -> pd.DataFrame:
    """
    Supprime les colonnes d'un DataFrame dont le pourcentage de valeurs manquantes
    est supérieur ou égal au seuil choisi. Affiche un diagnostic par tranches de 20 %.
    
    Parameters
    ----------
    df : pd.DataFrame
        Le DataFrame à analyser.
    seuil : float, optional (default=100)
        Pourcentage de valeurs manquantes à partir duquel une colonne est supprimée.
    inplace : bool, optional (default=True)
        Si True, modifie directement le DataFrame fourni.
        Si False, retourne une copie sans les colonnes supprimées.
    
    Returns
    -------
    pd.DataFrame
        Le DataFrame sans les colonnes supprimées.
    """
    if len(df) == 0:
        print("\nLe DataFrame est vide, aucune analyse possible.\n")
        return df.copy() if not inplace else df
    
    # Calcul du pourcentage de valeurs manquantes par colonne
    tx_vide = (df.isnull().sum() / len(df) * 100).round(2)
    
    # Définition des tranches de 20 %
    bins = list(range(0, 121, 20))
    categories = pd.cut(tx_vide, bins=bins, right=False)
    
    print("\nRépartition des colonnes par tranches de 20% de valeurs manquantes :")
    for interval in categories.cat.categories:
        cols_in_range = tx_vide[categories == interval].index.tolist()
        if cols_in_range:
            print(f"{interval}: {len(cols_in_range)} colonnes")
            print(" ->", ", ".join(cols_in_range))
    
    # Colonnes à supprimer
    col_a_sup = tx_vide[tx_vide >= seuil].index
    
    if len(col_a_sup) > 0:
        print(f"\nNombre de colonnes à supprimer : {len(col_a_sup)}")
        print("Colonnes concernées :")
        print(tx_vide[col_a_sup], "\n")
        if inplace:
            df.drop(columns=col_a_sup, inplace=True)
            return df
        else:
            return df.drop(columns=col_a_sup)
    else:
        print("\nAucune colonne à supprimer selon le seuil choisi.")
        return df.copy() if not inplace else df