import pandas as pd
def fct_nettoyer_colonne_objet(df):
    """
    Met en minuscules et supprime les espaces parasites
    pour toutes les colonnes de type object ou category.
    
    Paramètres
    ----------
    df : pd.DataFrame
        Le DataFrame à nettoyer
    
    Retour
    ------
    pd.DataFrame
        DataFrame avec colonnes object/category harmonisées
    """
    colonnes_objet = df.select_dtypes(include=["object", "category"]).columns
    for col in colonnes_objet:
        df[col] = df[col].str.strip().str.lower()
    return df