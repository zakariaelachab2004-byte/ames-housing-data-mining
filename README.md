# Donnees

Le pipeline telecharge automatiquement Ames Housing depuis OpenML avec `data_id=41211`.

Source exigee par le sujet :
- Dataset : Ames Housing Dataset
- Source : OpenML ou Kaggle
- Cible : `Sale_Price`

Les fichiers telecharges ou exportes localement doivent rester dans `data/raw/` ou `data/processed/`.
# Projet 6 - Ames Housing

Ce projet realise le sujet 6 du cahier des charges Data Mining : prediction du prix de maisons avec le dataset Ames Housing.

## Objectif

Predire `Sale_Price` a partir des caracteristiques d'un logement a Ames, Iowa, puis interpreter les variables qui expliquent le mieux le prix.

## Source du dataset

- Dataset : Ames Housing Dataset
- Source principale : OpenML
- Identifiant reproductible : `data_id=41211`
- Methode de chargement : `fetch_openml(data_id=41211)`
- Cible : `Sale_Price`

Le script sauvegarde automatiquement la source et les colonnes dans `data/raw/source_metadata.json`.

## Structure du projet

- `notebooks/01_ames_housing_data_mining.ipynb` : notebook principal, structure selon le cahier des charges.
- `src/` : code reutilisable pour chargement, feature engineering, modelisation et rapport.
- `reports/figures/` : figures obligatoires generees.
- `reports/tables/` : tableaux de valeurs manquantes, modeles, variables influentes et erreurs.
- `requirements.txt` : dependances Python.

## Execution

Installer les dependances :

```powershell
pip install -r requirements.txt
```

Lancer tout le pipeline :

```powershell
python -m src.run_project
```

Ou executer le notebook `notebooks/01_ames_housing_data_mining.ipynb` cellule par cellule.

## Modeles compares

Tous les modeles utilisent le meme pipeline de pretraitement :

- Linear Regression
- Ridge
- Lasso
- ElasticNet
- Random Forest Regressor

La validation croisee est faite en 5 folds. Les metriques finales sont MAE, RMSE et R2, adaptees a un probleme de regression.

## Figures attendues

- Histogramme de `Sale_Price`
- Histogramme de `log(Sale_Price)`
- Relation surface/prix
- Prix selon quartier
- Top corrélations avec Sale_Price
- Top variables influentes
- Erreur par quartier

## Remarque

Le fichier data/raw/ames_housing_openml.csv est inclus afin de permettre une exécution locale sans dépendre uniquement d’Internet. La source OpenML reste documentée dans data/raw/source_metadata.json.
