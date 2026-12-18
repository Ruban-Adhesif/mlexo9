from pathlib import Path

import joblib
import pandas as pd

from features import matrice_features

ROOT = Path(__file__).resolve().parent


def main():
    test = pd.read_csv(ROOT / "data" / "test.csv")
    model = joblib.load(ROOT / "model.joblib")

    predictions = model.predict(matrice_features(test)).astype(int)
    resultat = pd.DataFrame(
        {
            "PassengerId": test["PassengerId"],
            "Survived": predictions,
        }
    )
    destination = ROOT / "predictions.csv"
    resultat.to_csv(destination, index=False)
    print(f"{len(resultat)} prédictions écrites dans {destination}")
    print(resultat["Survived"].value_counts().to_string())


if __name__ == "__main__":
    main()
