import pandas as pd


TITRES_CONNUS = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    "Ms": "Miss",
    "Mlle": "Miss",
    "Mme": "Mrs",
}


def ajouter_features(df):
    """Ajoute des variables utiles à partir des colonnes brutes."""
    out = df.copy()
    titre = out["Name"].str.extract(r",\s*([^.]+)\.", expand=False).str.strip()
    out["Title"] = titre.map(TITRES_CONNUS).fillna("Rare")
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    return out


FEATURES = [
    "Pclass",
    "Sex",
    "Age",
    "Fare",
    "Embarked",
    "Title",
    "FamilySize",
    "SibSp",
    "Parch",
    "IsAlone",
    "HasCabin",
]


def matrice_features(df):
    return ajouter_features(df)[FEATURES]
