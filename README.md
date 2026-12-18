# Titanic — prédiction de la survie

Modèle qui prédit si un passager du Titanic aurait survécu (`Survived`) à partir des informations du billet.

Les fichiers `data/train.csv` et `data/test.csv` sont ceux de la compétition Kaggle [Titanic](https://www.kaggle.com/competitions/titanic/). Le jeu de test ne contient pas la colonne `Survived`. Les prédictions sont produites par le modèle entraîné ici, sans utiliser de réponses toutes faites.

## Lancer le projet

```bash
pip install -r requirements.txt
python train.py
python predict.py
```

`train.py` compare une régression logistique, un KNN et une forêt aléatoire avec `GridSearchCV` (5 folds, accuracy), puis sauvegarde le meilleur pipeline dans `model.joblib`.

`predict.py` recharge ce pipeline et écrit `predictions.csv` :

```text
PassengerId,Survived
892,0
893,0
894,0
```

## Préparation

`features.py` construit des variables avant le pipeline :

- `Title`, extrait du nom (Mr, Mrs, Miss, Master, Rare)
- `FamilySize` = SibSp + Parch + 1
- `IsAlone`
- `HasCabin` (la cabine est trop souvent absente pour être utilisée telle quelle)

Le pipeline, ajusté uniquement sur le train :

- médiane pour `Age`, `Fare` et les variables numériques
- catégorie la plus fréquente pour les variables qualitatives
- `OneHotEncoder` pour `Pclass`, `Sex`, `Embarked`, `Title`, `IsAlone`, `HasCabin`
- `StandardScaler` sur les variables numériques

## Résultat de la validation croisée

| Modèle | Accuracy moyenne |
|---|---|
| Régression logistique | 0,831 |
| KNN | 0,816 |
| Forêt aléatoire | 0,832 |

Le modèle retenu est la forêt aléatoire (`n_estimators=200`, `max_depth=8`).
