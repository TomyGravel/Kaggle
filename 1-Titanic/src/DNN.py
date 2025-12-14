# Ce script sert à entraîner un modèle de machine learning (réseau de neurones) sur le jeu de données Titanic.
# Il utilise les bibliothèques pandas et TensorFlow/Keras pour le traitement des données et la modélisation.

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Dense, Dropout
from tensorflow.keras.utils import to_categorical

# Chargement des données
data = pd.read_csv('dataset/train.csv')
print("Données chargées avec succès.")

# créeation d'une nouvelle feature 'rank' basée sur le titre dans le nom
def extract_title(name):
    if 'Mr.' in name:
        return 1
    elif 'Miss.' in name:
        return 2
    elif 'Mrs.' in name:
        return 3
    elif 'Master.' in name:
        return 4
    elif 'Rev.' in name:
        return 5
    elif 'Don.' in name:
        return 6
    else:
        return 7
data['TitleRank'] = data['Name'].apply(extract_title)

data['FamilySize'] = data['SibSp'] + data['Parch'] + 1

# Préparation des données
data = data.drop(['Name', 'Ticket', 'Cabin'], axis=1)  # Suppression des colonnes non pertinentes
data['Age'].fillna(data['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge
data['Embarked'].fillna(data['Embarked'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour l'embarquement
data = pd.get_dummies(data, columns=['Sex', 'Embarked'], drop_first=True)  # Encodage des variables catégorielles

X = data.drop('Survived', axis=1)
y = to_categorical(data['Survived'], num_classes=2)  # Encodage one-hot pour la variable cible
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
print("Données préparées pour l'entraînement.")

# Création du modèle de réseau de neurones
model = Sequential()
model.add(Dense(128, input_dim=X_train.shape[1], activation='relu'))
# 64 neurones dans la première couche cachée avec fonction d'activation ReLU
model.add(Dropout(0.2))
# 0.1 dropout pour réduire le surapprentissage
model.add(Dense(64, activation='relu'))
# 32 neurones dans la deuxième couche cachée avec fonction d'activation ReLU
model.add(Dropout(0.3))
# 0.1 dropout pour réduire le surapprentissage
model.add(Dense(32, activation='relu'))
# 16 neurones dans la troisieme couche cachée avec fonction d'activation ReLU
model.add(Dropout(0.5))
# 0.1 dropout pour réduire le surapprentissage
model.add(Dense(2, activation='softmax')) 
# Couche de sortie avec 2 neurones (pour les classes 0 et 1) et fonction d'activation softmax
model.compile(loss='categorical_crossentropy', optimizer='adam', metrics=['accuracy']) 
print("Modèle de réseau de neurones créé.")
# Ce réseau de neuronnes est défini avec deux couches cachées, utilisant la fonction d'activation ReLU et une couche de sortie softmax pour la classification binaire.
# Le modèle est compilé avec la perte de catégorielle croisée et l'optimiseur Adam.
# le nombre de neurones et de couches, ainsi que les taux de dropout, peuvent être ajustés pour optimiser les performances.
# Pour cela il faut changer les hyperparamètres et tester différentes configurations.
# Par example, on peut augmenter le nombre de couches ou de neurones, ou modifier les taux de dropout pour voir comment cela affecte la précision du modèle.
# Si le modèle surapprend (overfitting), on peut augmenter le dropout ou ajouter plus de données d'entraînement.


# Entraînement du modèle
model.fit(X_train, y_train, epochs=100, batch_size=32, validation_split=0.2, verbose=1)
print("Modèle entraîné avec succès.")
# Évaluation du modèle
loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Précision du modèle : {accuracy:.2f}")

from sklearn.metrics import confusion_matrix
y_pred = model.predict(X_test)
y_pred_classes = y_pred.argmax(axis=1)
y_true = y_test.argmax(axis=1)
print(confusion_matrix(y_true, y_pred_classes))

# visualisation de la matrice de confusion
import matplotlib.pyplot as plt
import seaborn as sns
cm = confusion_matrix(y_true, y_pred_classes)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=['Non Survécu', 'Survécu'], yticklabels=['Non Survécu', 'Survécu'])
plt.ylabel('Vrai label')
plt.xlabel('Label prédit')
plt.title('Matrice de Confusion')
plt.show()

# Création d'un dataset avec les erreurs de predictions
errors = (y_pred_classes != y_true)
y_pred_errors = y_pred[errors]
y_true_errors = y_true[errors]
X_test_errors = X_test[errors]
print(f"Nombre d'erreurs de prédiction : {len(y_pred_errors)}")

# Calcul et affichage de la courbe ROC
from sklearn.metrics import roc_curve, auc
fpr, tpr, _ = roc_curve(y_true, y_pred[:, 1])
roc_auc = auc(fpr, tpr)
plt.figure()
plt.plot(fpr, tpr, color='darkorange', lw=2, label=f'Courbe ROC (AUC = {roc_auc:.2f})')
plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
plt.xlim([0.0, 1.0])
plt.ylim([0.0, 1.05])
plt.xlabel('Taux de Faux Positifs')
plt.ylabel('Taux de Vrais Positifs')
plt.title('Courbe ROC')
plt.legend(loc='lower right')
plt.show()

# Affichage des features des données d'erreurs
feature_names = X.columns
error_df = pd.DataFrame(X_test_errors, columns=feature_names)
error_df['TrueLabel'] = y_true_errors
error_df['PredictedLabel'] = y_pred_errors.argmax(axis=1)
print("Données des erreurs de prédiction :")
print(error_df.head())



# Le modèle atteint une précision d'environ 0.83 sur les données de test.
# Des optimizations supplémentaires peuvent inclure :
# - Ajustement de l'architecture du réseau (nombre de couches, nombre de neurones)
# - Modification des hyperparamètres (taux d'apprentissage, taille du batch, nombre d'époques)
# - Utilisation de techniques de régularisation supplémentaires
# - Exploration de différentes fonctions d'activation
# - Utilisation de techniques d'augmentation des données ou d'ingénierie des caractéristiques
# - Validation croisée pour une meilleure évaluation du modèle
# - Enregistrement du modèle entraîné pour une utilisation future
# - Analyse des erreurs pour comprendre où le modèle se trompe et comment l'améliorer
# - Expérimentation avec d'autres architectures de modèles, comme les réseaux convolutifs ou récurrents, si applicable.
# - Utilisation de callbacks Keras pour ajuster dynamiquement le taux d'apprentissage ou arrêter l'entraînement tôt en cas de surapprentissage.
# - Intégration avec des outils de suivi des expériences pour mieux gérer les différentes versions du modèle et leurs performances.
# - Test sur des ensembles de données externes pour évaluer la généralisation du modèle.
# - Collaboration avec des experts en domaine pour comprendre les caractéristiques importantes et améliorer la sélection des fonctionnalités
# - Exploration de techniques avancées comme l'ensemble learning (bagging, boosting) pour combiner plusieurs modèles et améliorer la performance globale.
# - Utilisation de frameworks de deep learning plus avancés ou de bibliothèques spécialisées pour des optimisations spécifiques.
# - Surveillance continue des performances du modèle en production et mise à jour régulière avec de nouvelles données.
# - Documentation complète du processus de modélisation pour faciliter la reproduction et la compréhension future.
# - Participation à des compétitions Kaggle pour comparer les performances avec d'autres approches et apprendre de nouvelles techniques.