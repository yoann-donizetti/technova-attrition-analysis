# TechNova — Analyse des causes de démission

## Contexte

Ce projet vise à identifier les causes potentielles du **taux de démission élevé** chez TechNova Partners, à partir de l’analyse de plusieurs sources de données RH (SIRH, évaluations annuelles, sondage interne). L’objectif est de fournir des **insights actionnables** pour les équipes RH et de proposer des leviers pour réduire les départs.

## Objectifs

- **Analyse exploratoire** : Mettre en évidence les différences clés entre les employés ayant quitté l’entreprise et ceux toujours en poste.
- **Modélisation supervisée** : Construire un modèle de classification pour prédire la probabilité de démission d’un employé.
- **Interprétabilité** : Identifier les facteurs les plus influents dans la décision de départ, à l’aide de SHAP.


## Données

Trois sources principales ont été mises à disposition :

- **SIRH** : Informations sur la fonction, l’âge, le salaire, l’ancienneté, et les données sociodémographiques des employés ([extrait_sirh.csv](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/1047_Data+Scientist+ML/P4_DSML_1047/extrait_sirh.csv)).
- **Évaluations annuelles** : Notes de performance et de satisfaction ([extrait_eval.csv](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/1047_Data+Scientist+ML/P4_DSML_1047/extrait_eval.csv)).
- **Sondage interne** : Données sur le bien-être, la satisfaction et l’indicateur de départ ([extrait_sondage.csv](https://s3.eu-west-1.amazonaws.com/course.oc-static.com/projects/1047_Data+Scientist+ML/P4_DSML_1047/extrait_sondage.csv)).

Les fichiers sont à déposer dans  [`data/raw/`](data/raw/).

## Structure du projet

- `notebook/01_analyse_preparatoire.ipynb` : Analyse exploratoire et visualisations
- `notebook/02_préparation des données.ipynb` : Nettoyage, fusion et préparation des jeux de données
- `notebook/03_modélisation.ipynb` : Modélisation, évaluation et interprétation (SHAP)
- `src/` : Fonctions de preprocessing, d’analyse et d’évaluation des modèles
- `data/` : Données brutes, intermédiaires et finales
- `model/` : Modèles entraînés et artefacts

## Installation

1. Installez Python 3.10 ou supérieur.
2. (Optionnel) Créez un environnement virtuel :
	```bash
	python -m venv .venv
	source .venv/bin/activate  # ou .venv\Scripts\activate sous Windows
	```
3. Installez les dépendances du projet :
	```bash
	pip install -r requirements.txt
	```
	ou via le fichier `pyproject.toml` si vous utilisez Poetry ou pip-tools.

## Dépendances principales

- pandas
- numpy
- matplotlib
- seaborn
- scikit-learn
- catboost
- shap

## Reproduire l’analyse

1. Placez les fichiers de données dans `data/raw/`.
2. Ouvrez le notebook `notebook/01_analyse_preparatoire.ipynb` dans Jupyter ou VS Code.
3. Exécutez les cellules dans l’ordre pour reproduire l’analyse exploratoire.
4. Ouvrez le notebook `notebook/02_préparation des données.ipynb` dans Jupyter ou VS Code, et exécutez les cellules dans l'ordre pour reproduire la préparation des données.
5. Consultez le notebook `notebook/03_modélisation.ipynb` pour l’interprétation des résultats et l’analyse des facteurs de démission.

## Étapes principales de l’analyse

- Import et exploration des jeux de données
- Nettoyage : gestion des valeurs manquantes, doublons, harmonisation des variables
- Fusion des sources et création des variables explicatives
- Analyse comparative entre démissionnaires et non-démissionnaires
- Construction et évaluation de modèles de classification
- Interprétation des résultats (SHAP) et recommandations RH

## Livrables

- Notebooks et scripts Python reproductibles
- Modèle de scoring de la probabilité de démission
- Support de présentation à destination des RH
