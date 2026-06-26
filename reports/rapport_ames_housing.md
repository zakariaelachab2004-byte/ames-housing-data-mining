# Projet 6 - Prediction du prix de maisons avec Ames Housing

## Source et version

- Dataset : Ames Housing Dataset
- Source : OpenML
- Identifiant OpenML : 41211
- Cible : `Sale_Price`
- Nombre de lignes : 2930
- Nombre de colonnes : 81

## Conformite au cahier des charges

Le notebook respecte les dix sections imposees : importation, chargement et preuve de source, comprehension du probleme, description du dataset, EDA, qualite des donnees, preprocessing, modelisation, evaluation, interpretation et limites.

Les rectifications appliquees sont les suivantes : source officielle documentee, pipeline commun pour tous les modeles, justification des valeurs manquantes, commentaires en francais, metriques adaptees a la regression, et absence de copie directe d'un notebook public.

## Objectif data mining

Le but est de predire le prix de vente d'un logement a Ames, Iowa, et d'identifier les caracteristiques qui expliquent le mieux ce prix. Le probleme est traite comme une regression supervisee.

## Preparation des donnees

La distribution de `Sale_Price` est analysee, puis une transformation logarithmique est appliquee lorsque l'asymetrie est forte. Transformation log utilisee : **Oui**.

Les valeurs manquantes sont traitees selon leur signification :

- `None` logique pour les equipements absents : sous-sol, garage, cheminee, piscine, allee, cloture.
- `0` logique pour les surfaces ou comptes associes a une absence d'equipement.
- mediane pour les variables numeriques restantes.
- modalite la plus frequente pour les variables categorielles restantes.

Les variables ordinales comme qualite, etat, exposition du sous-sol, finition du garage et fonctionnalite sont encodees selon leur ordre metier.

## Feature engineering

Variables derivees creees :

- `age_house`
- `age_remod`
- `total_bathrooms`
- `total_porch_area`
- `total_sf`
- `has_garage`
- `has_basement`
- `quality_condition_score`

## Outliers

Les outliers majeurs sont detectes, notamment les maisons avec tres grande surface habitable et prix atypiquement faible. Ils sont marques afin de justifier leur traitement et d'eviter une suppression massive non documentee.

## Modelisation

Tous les modeles utilisent un pipeline commun :

- feature engineering Ames Housing
- imputation
- standardisation numerique
- encodage one-hot categoriel
- modele de regression

Modeles compares :

- Linear Regression
- Ridge
- Lasso
- ElasticNet
- Random Forest Regressor

Validation croisee : 5-fold sur l'ensemble d'entrainement. Les scores CV sont calcules dans l'espace de modelisation ; les scores de test final sont reconvertis en prix reels lorsque la cible est transformee en log.

## Resultats

| model             |   cv_MAE_model_space |   cv_RMSE_model_space |   cv_R2 |   test_MAE |   test_RMSE |   test_R2 |
|:------------------|---------------------:|----------------------:|--------:|-----------:|------------:|----------:|
| Ridge             |               0.0803 |                0.12   |  0.9114 |    12595.5 |     18253.7 |    0.9587 |
| ElasticNet        |               0.08   |                0.1201 |  0.9112 |    12721.3 |     18590   |    0.9571 |
| Lasso             |               0.0812 |                0.1216 |  0.909  |    13064.3 |     19214   |    0.9542 |
| Linear Regression |               0.0838 |                0.1345 |  0.8881 |    13181.4 |     19315.7 |    0.9537 |
| Random Forest     |               0.0888 |                0.1338 |  0.8897 |    14475.6 |     23319.8 |    0.9325 |

Meilleur modele final : **Ridge**.

## Variables les plus influentes

| feature                     |   importance |
|:----------------------------|-------------:|
| Overall_Qual                |       0.0965 |
| Neighborhood_Crawford       |       0.0794 |
| Neighborhood_Green_Hills    |       0.0783 |
| MS_Zoning_C_all             |       0.0766 |
| Exterior_1st_AsbShng        |       0.0747 |
| MS_Zoning_A_agr             |       0.0732 |
| Sale_Condition_Abnorml      |       0.0725 |
| Exterior_1st_BrkFace        |       0.0655 |
| Neighborhood_Meadow_Village |       0.0623 |
| Overall_Cond                |       0.0572 |

## Figures obligatoires

Les figures sont disponibles dans `reports/figures/` :

- `01_distribution_sale_price.png`
- `02_distribution_log_sale_price.png`
- `03_surface_vs_price.png`
- `04_price_by_neighborhood.png`
- `05_top_correlations.png`
- `06_top_variables.png`
- `07_error_by_neighborhood.png`

## Limites

Le dataset concerne Ames, Iowa. Les conclusions ne doivent donc pas etre generalisees directement a d'autres villes ou marches immobiliers. Les prix dependent aussi du contexte temporel, economique et local non entierement capture par les variables.

## Extension avancee

L'erreur est analysee par quartier dans `reports/tables/error_by_neighborhood.csv`, afin d'identifier les segments immobiliers les plus difficiles a predire.
