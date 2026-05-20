import pandas as pd
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder

def fct_encode_features(df_num=None, df_bool=None, df_cat_onehot=None, df_cat_ordinal=None, ordinal_categories=None):
    """
    Encode et concatène les DataFrames numériques, booléens et catégoriels.
    
    Args:
        df_num (pd.DataFrame): variables numériques
        df_bool (pd.DataFrame): variables booléennes
        df_cat_onehot (pd.DataFrame): variables catégorielles à encoder en OneHot
        df_cat_ordinal (pd.DataFrame): variables catégorielles à encoder en Ordinal
        ordinal_categories (list of lists): ordre des catégories pour chaque variable ordinale
    
    Returns:
        pd.DataFrame: DataFrame encodé et concaténé
    """
    
    encoded_parts = []
    
    # --- Numériques ---
    if df_num is not None and not df_num.empty:
        scaler = StandardScaler()
        df_num_scaled = pd.DataFrame(
            scaler.fit_transform(df_num),
            columns=df_num.columns,
            index=df_num.index
        )
        encoded_parts.append(df_num_scaled)
    
    # --- Booléens ---
    if df_bool is not None and not df_bool.empty:
        df_bool_int = df_bool.astype(int)
        encoded_parts.append(df_bool_int)
    
    # --- Catégorielles OneHot ---
    if df_cat_onehot is not None and not df_cat_onehot.empty:
        onehot = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
        df_onehot = pd.DataFrame(
            onehot.fit_transform(df_cat_onehot),
            columns=onehot.get_feature_names_out(df_cat_onehot.columns),
            index=df_cat_onehot.index
        )
        encoded_parts.append(df_onehot)
    
    # --- Catégorielles Ordinal ---
    if df_cat_ordinal is not None and not df_cat_ordinal.empty:
        # Si aucune liste de catégories n'est fournie → utiliser "auto"
        if ordinal_categories is None:
            ordinal = OrdinalEncoder(categories="auto")
        else:
            ordinal = OrdinalEncoder(categories=ordinal_categories)
        
        df_ordinal = pd.DataFrame(
            ordinal.fit_transform(df_cat_ordinal),
            columns=df_cat_ordinal.columns,
            index=df_cat_ordinal.index
        )
        encoded_parts.append(df_ordinal)
    
    # --- Fusion finale ---
    if encoded_parts:
        df_encoded = pd.concat(encoded_parts, axis=1)
    else:
        df_encoded = pd.DataFrame()  # DataFrame vide si rien à encoder
    
    return df_encoded