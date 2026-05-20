import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

def fct_group_ratios(df, group_cols, count_col_name="effectif", ratio_col_name="ratio"):
    """
    Calcule les effectifs et les ratios par combinaison de colonnes.

    Parameters
    ----------
    df : pd.DataFrame
        Le DataFrame source.
    group_cols : list
        Liste des colonnes sur lesquelles grouper (ex: ["domaine_etude","departement","a_quitte_l_entreprise"]).
    count_col_name : str, optional
        Nom de la colonne des effectifs (par défaut "effectif").
    ratio_col_name : str, optional
        Nom de la colonne des ratios (par défaut "ratio").

    Returns
    -------
    pd.DataFrame
        DataFrame avec colonnes groupées, effectifs et ratios.
    """
    result = (
        df.groupby(group_cols)
          .size()
          .reset_index(name=count_col_name)
    )
    result[ratio_col_name] = (
        result[count_col_name] /
        result.groupby(group_cols[:-1])[count_col_name].transform("sum")
    )
    return result