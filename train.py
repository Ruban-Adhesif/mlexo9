from pathlib import Path

import joblib
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from features import matrice_features

ROOT = Path(__file__).resolve().parent
NUMERIC = ["Age", "Fare", "FamilySize", "SibSp", "Parch"]
CATEGORICAL = ["Pclass", "Sex", "Embarked", "Title", "IsAlone", "HasCabin"]


def build_preprocessor():
    return ColumnTransformer(
        [
            (
                "num",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="median")),
                        ("scaler", StandardScaler()),
                    ]
                ),
                NUMERIC,
            ),
            (
                "cat",
                Pipeline(
                    [
                        ("imputer", SimpleImputer(strategy="most_frequent")),
                        (
                            "encoder",
                            OneHotEncoder(handle_unknown="ignore", sparse_output=False),
                        ),
                    ]
                ),
                CATEGORICAL,
            ),
        ]
    )


def main():
    train = pd.read_csv(ROOT / "data" / "train.csv")
    X = matrice_features(train)
    y = train["Survived"]

    candidats = [
        (
            "Logistic Regression",
            LogisticRegression(max_iter=1000),
            {"model__C": [0.3, 1, 3]},
        ),
        (
            "KNN",
            KNeighborsClassifier(),
            {"model__n_neighbors": [3, 5, 11], "model__weights": ["uniform", "distance"]},
        ),
        (
            "Random Forest",
            RandomForestClassifier(random_state=42),
            {"model__n_estimators": [200], "model__max_depth": [4, 6, 8]},
        ),
    ]

    meilleur_nom = None
    meilleur_score = -1
    meilleure_recherche = None

    for nom, estimateur, grille in candidats:
        pipeline = Pipeline(
            [
                ("prep", build_preprocessor()),
                ("model", estimateur),
            ]
        )
        recherche = GridSearchCV(
            pipeline,
            grille,
            cv=5,
            scoring="accuracy",
        )
        recherche.fit(X, y)
        print(f"{nom}: {recherche.best_score_:.4f} {recherche.best_params_}")
        if recherche.best_score_ > meilleur_score:
            meilleur_nom = nom
            meilleur_score = recherche.best_score_
            meilleure_recherche = recherche

    model = meilleure_recherche.best_estimator_
    joblib.dump(model, ROOT / "model.joblib")
    print(f"Modèle retenu : {meilleur_nom} ({meilleur_score:.4f})")
    print(f"Sauvegardé dans {ROOT / 'model.joblib'}")


if __name__ == "__main__":
    main()
