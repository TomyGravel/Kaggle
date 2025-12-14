# Titanic - Machine Learning from Disaster

## Introduction

- Ce projet porte sur le challenge Kaggle "Titanic - Machine Learning from Disaster".
- L'objectif est de construire un modele de machine learning capable de predire la survie des passagers du Titanic.

## Jeux de donnees

- `train.csv` : utilise pour l'apprentissage du modele. Il contient les caracteristiques des passagers ainsi que leur statut de survie (`Survived`).
- `test.csv` : reserve a l'evaluation. Il contient les memes caracteristiques, sans la colonne `Survived`.

## Resultat attendu

- Produire un fichier `submission.csv` comprenant :
	- `PassengerId` : identifiant unique des passagers du fichier `test.csv`.
	- `Survived` : prediction (0 = non, 1 = oui) issue du modele entraine.

## Etapes generales

1. Explorer les donnees (`train.csv`) pour comprendre les variables disponibles et traiter les valeurs manquantes.
2. Preparer les donnees (nettoyage, encodage, creation de nouvelles features si necessaire).
3. Entrainement du modele de machine learning sur le jeu `train.csv`.
4. Generation des predictions sur `test.csv`.
5. Export des predictions dans `submission.csv` pour depot sur Kaggle.

## Ressources utiles

- Page du concours Kaggle : https://www.kaggle.com/c/titanic


