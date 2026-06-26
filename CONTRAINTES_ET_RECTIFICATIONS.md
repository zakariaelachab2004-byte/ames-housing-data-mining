# Contraintes generales et rectifications appliquees

Ce fichier sert de checklist de conformite avec le cahier des charges.

## Structure obligatoire du notebook

- [x] `01_import_libraries` : importation propre des bibliotheques.
- [x] `02_load_dataset` : chargement du dataset et preuve de la source.
- [x] `03_problem_understanding` : reformulation de la problematique.
- [x] `04_dataset_description` : description des variables, dimensions et cible.
- [x] `05_exploratory_data_analysis` : statistiques, visualisations et commentaires.
- [x] `06_data_quality_and_cleaning` : valeurs manquantes, doublons, incoherences, outliers.
- [x] `07_preprocessing` : encodage, normalisation, split, pipeline.
- [x] `08_modeling_or_clustering` : application des methodes demandees.
- [x] `09_evaluation` : metriques adaptees, tableaux et figures.
- [x] `10_interpretation_and_limits` : interpretation, limites, pistes d'amelioration.

## Contraintes generales

- [x] Nouveau dataset non utilise en atelier : Ames Housing.
- [x] Source officielle documentee : OpenML `data_id=41211`.
- [x] Notebook executable du debut a la fin.
- [x] `requirements.txt` fourni.
- [x] Dataset ou lien source fourni : chargement OpenML reproductible.

## Regles anti-copie

- [x] Pas de reprise directe d'un notebook Kaggle ou GitHub.
- [x] Analyses personnelles ajoutees :
  - feature engineering adapte au metier immobilier ;
  - comparaison de modeles lineaires, regularises et non lineaires ;
  - analyse d'erreur par quartier ;
  - discussion de la limite geographique Ames, Iowa.
- [x] Chaque graphique est accompagne d'un commentaire dans le notebook ou le rapport.
- [x] Chaque choix de nettoyage est justifie.

## Checklist finale

- [x] Le lien source du dataset est indique dans le notebook et le rapport.
- [x] Le notebook charge le dataset avec une methode reproductible.
- [x] Les colonnes, la cible et le type de tache sont clairement identifies.
- [x] Les valeurs manquantes et outliers sont traites ou justifies.
- [x] Les visualisations sont commentees.
- [x] Les modeles sont adaptes au probleme de regression.
- [x] Les metriques sont adaptees : MAE, RMSE et R2.
- [x] Les resultats sont interpretes.
- [x] Une section limites et ameliorations futures est presente.
- [x] Notebook, source des donnees et `requirements.txt` sont fournis dans le projet.

## Rectifications specifiques au sujet 6

- [x] Ne pas utiliser le sujet Kaggle House Prices comme projet principal.
- [x] Utiliser Ames Housing OpenML ou version equivalente documentee.
- [x] Ne pas supprimer massivement les colonnes manquantes sans justification.
- [x] Comparer les modeles avec un pipeline commun.
- [x] Inclure au moins cinq variables derivees.
- [x] Utiliser une validation croisee 5-fold.
- [x] Evaluer le test final avec MAE, RMSE et R2.
- [x] Interpretrer les variables les plus influentes.
- [x] Discuter la limite geographique du dataset.
