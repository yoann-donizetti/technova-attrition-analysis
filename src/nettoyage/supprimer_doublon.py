import pandas as pd
# Suppression des doublons d'un data frame
def fct_vider_doublon_df(df: pd.DataFrame, inplace: bool = True) -> pd.DataFrame:
    """
    Supprime les doublons d'un DataFrame et informe l'utilisateur.
    
    Parameters
    ----------
    df : pd.DataFrame
        Le DataFrame à traiter.
    inplace : bool, optional (default=True)
        Si True, modifie directement le DataFrame fourni.
        Si False, retourne une copie sans doublons.
    
    Returns
    -------
    pd.DataFrame
        Le DataFrame sans doublons.
    """
    nb_doublons = df.duplicated().sum()

    if nb_doublons > 0:
        print(f"\nIl y a {nb_doublons} doublon(s).\n")
    else:
        print("\nIl n'y a pas de doublons.\n")

    if inplace:
        df.drop_duplicates(inplace=True)
        return df
    else:
        return df.drop_duplicates()