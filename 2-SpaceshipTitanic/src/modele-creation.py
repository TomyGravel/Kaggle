# ce script sert à créer un modèle de machine learning pour prédire le transport des passagers du Spaceship Titanic.
# Il utilise les bibliothèques pandas et scikit-learn pour le traitement des données et la modélisation.
# Le modèle sera sauvegardé dans un fichier pickle pour une utilisation ultérieure.

import pandas as pd
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.preprocessing import StandardScaler
import pickle


# ============================================================================
# FONCTIONS DE MODÈLES AVEC OPTIMISATION DES HYPERPARAMÈTRES
# ============================================================================

def train_random_forest(X_train, y_train, X_val, y_val):
    """
    Entraîne un modèle RandomForest avec recherche des meilleurs hyperparamètres.
    
    Returns:
        dict: Contient le modèle, le scaler (None pour RF), et les métriques
    """
    print("=" * 60)
    print("RANDOM FOREST - Recherche des meilleurs hyperparamètres...")
    print("=" * 60)
    
    param_grid = {
        'n_estimators': [50, 100, 200, 300],
        'max_depth': [None, 10, 20, 30],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'max_features': ['sqrt', 'log2', None]
    }
    
    grid_search = GridSearchCV(
        RandomForestClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\nMeilleurs paramètres : {grid_search.best_params_}")
    print(f"Meilleur score CV : {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_val_pred = model.predict(X_val)
    accuracy = (y_val == y_val_pred).mean()
    print(f"Précision sur l'ensemble de validation : {accuracy:.4f}")
    
    # Affichage de l'importance des features
    print("\nImportance des features :")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.to_string(index=False))
    
    return {
        'model': model,
        'scaler': None,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'val_accuracy': accuracy,
        'model_name': 'RandomForest'
    }


def train_gradient_boosting(X_train, y_train, X_val, y_val):
    """
    Entraîne un modèle Gradient Boosting (BDT) avec recherche des meilleurs hyperparamètres.
    
    Returns:
        dict: Contient le modèle, le scaler (None pour GBT), et les métriques
    """
    print("=" * 60)
    print("GRADIENT BOOSTING - Recherche des meilleurs hyperparamètres...")
    print("=" * 60)
    
    param_grid = {
        'n_estimators': [100, 200, 300],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 10],
        'min_samples_split': [2, 5, 10],
        'min_samples_leaf': [1, 2, 4],
        'subsample': [0.8, 0.9, 1.0]
    }
    
    grid_search = GridSearchCV(
        GradientBoostingClassifier(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train, y_train)
    
    print(f"\nMeilleurs paramètres : {grid_search.best_params_}")
    print(f"Meilleur score CV : {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_val_pred = model.predict(X_val)
    accuracy = (y_val == y_val_pred).mean()
    print(f"Précision sur l'ensemble de validation : {accuracy:.4f}")
    
    # Affichage de l'importance des features
    print("\nImportance des features :")
    feature_importance = pd.DataFrame({
        'feature': X_train.columns,
        'importance': model.feature_importances_
    }).sort_values('importance', ascending=False)
    print(feature_importance.to_string(index=False))
    
    return {
        'model': model,
        'scaler': None,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'val_accuracy': accuracy,
        'model_name': 'GradientBoosting'
    }


def train_svm(X_train, y_train, X_val, y_val):
    """
    Entraîne un modèle SVM avec recherche des meilleurs hyperparamètres.
    Les données sont normalisées (important pour SVM).
    
    Returns:
        dict: Contient le modèle, le scaler, et les métriques
    """
    print("=" * 60)
    print("SVM - Recherche des meilleurs hyperparamètres...")
    print("=" * 60)
    
    # Normalisation des données (important pour SVM)
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    param_grid = {
        'C': [0.1, 1, 10, 100],
        'gamma': ['scale', 0.001, 0.01, 0.1, 1],
        'kernel': ['rbf', 'poly', 'sigmoid']
    }
    
    grid_search = GridSearchCV(
        SVC(random_state=42),
        param_grid,
        cv=5,
        scoring='accuracy',
        n_jobs=-1,
        verbose=1
    )
    
    grid_search.fit(X_train_scaled, y_train)
    
    print(f"\nMeilleurs paramètres : {grid_search.best_params_}")
    print(f"Meilleur score CV : {grid_search.best_score_:.4f}")
    
    model = grid_search.best_estimator_
    y_val_pred = model.predict(X_val_scaled)
    accuracy = (y_val == y_val_pred).mean()
    print(f"Précision sur l'ensemble de validation : {accuracy:.4f}")
    
    # Note: SVM n'a pas d'attribut feature_importances_
    print("\nNote: SVM n'a pas d'importance des features native.")
    print("Utilisez permutation importance ou SHAP pour l'interprétabilité.")
    
    return {
        'model': model,
        'scaler': scaler,
        'best_params': grid_search.best_params_,
        'cv_score': grid_search.best_score_,
        'val_accuracy': accuracy,
        'model_name': 'SVM'
    }


def save_model(result, filename=None):
    """
    Sauvegarde le modèle et le scaler dans un fichier pickle.
    
    Args:
        result: Dictionnaire retourné par une fonction d'entraînement
        filename: Nom du fichier (optionnel, généré automatiquement si non fourni)
    """
    if filename is None:
        filename = f"spaceship_titanic_{result['model_name']}.pkl"
    
    with open(filename, 'wb') as f:
        pickle.dump({
            'model': result['model'],
            'scaler': result['scaler'],
            'best_params': result['best_params'],
            'cv_score': result['cv_score'],
            'val_accuracy': result['val_accuracy']
        }, f)
    
    print(f"\nModèle sauvegardé dans : {filename}")


# ============================================================================
# CHARGEMENT ET PRÉPARATION DES DONNÉES
# ============================================================================

# Chargement des données
data = pd.read_csv('dataset/train.csv')
print("Données chargées avec succès.")
print()
print(data.head(30))
# Préparation des données
data = data.drop(['Name','PassengerId'], axis=1)

data['Age'].fillna(data['Age'].median(), inplace=True)  # Remplissage des valeurs manquantes pour l'âge
data['HomePlanet'].fillna(data['HomePlanet'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour HomePlanet
data['CryoSleep'].fillna(data['CryoSleep'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour CryoSleep
data['Cabin'].fillna('Unknown', inplace=True)  # Remplissage des valeurs manquantes pour Cabin
data['Destination'].fillna(data['Destination'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour Destination
data['VIP'].fillna(data['VIP'].mode()[0], inplace=True)  # Remplissage des valeurs manquantes pour VIP
data['RoomService'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour RoomService
data['FoodCourt'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour FoodCourt
data['ShoppingMall'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour ShoppingMall
data['Spa'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour Spa
data['VRDeck'].fillna(0, inplace=True)  # Remplissage des valeurs manquantes pour VRDeck

# Remplissage des valeurs manquantes
data['Age'].fillna(data['Age'].median(), inplace=True) # remplir les âges manquants par la médiane
data['HomePlanet'].fillna(data['HomePlanet'].mode()[0], inplace=True) # remplir les planètes manquantes par la valeur la plus fréquente
data['CryoSleep'].fillna(data['CryoSleep'].mode()[0], inplace=True) # remplir les valeurs manquantes de CryoSleep par la valeur la plus fréquente
data['Cabin'].fillna('Unknown', inplace=True) # remplir les cabines manquantes par 'Unknown'
data['Destination'].fillna(data['Destination'].mode()[0], inplace=True) # remplir les destinations manquantes par la valeur la plus fréquente
data['RoomService'].fillna(0, inplace=True) # remplir les services manquants par 0
data['FoodCourt'].fillna(0, inplace=True) # remplir les services manquants par 0
data['ShoppingMall'].fillna(0, inplace=True) # remplir les services manquants par 0
data['Spa'].fillna(0, inplace=True) # remplir les services manquants par 0
data['VRDeck'].fillna(0, inplace=True) # remplir les services manquants par 0

# suppression des lignes avec des valeurs manquantes restantes
data = data.dropna()
# Encodage des variables catégorielles
data['Transported'] = data['Transported'].map({False: 0, True: 1})
data['HomePlanet'] = data['HomePlanet'].astype('category').cat.codes
data['Destination'] = data['Destination'].astype('category').cat.codes
data['CryoSleep'] = data['CryoSleep'].map({False: 0, True: 1})
data['VIP'] = data['VIP'].map({False: 0, True: 1})
data['Cabin'] = data['Cabin'].astype('category').cat.codes



# creation d'une nouvelle feature 'TotalSpent' basée sur la somme des dépenses dans les différents services
data['TotalSpent'] = data['RoomService'] + data['FoodCourt'] + data['ShoppingMall'] + data['Spa'] + data['VRDeck']
#data = data.drop(['RoomService', 'FoodCourt', 'ShoppingMall', 'Spa', 'VRDeck'], axis=1)
# grouper par tranche de part dépensé

# grouper par tranche d'age
#data['AgeGroup'] = pd.cut(data['Age'], bins=[-1, 20, 30, 50, 100], labels=False)
#data = data.drop('Age', axis=1)  # suppression de la colonne Age originale car redondante avec AgeGroup

# ajout d'une feature 'CabinDeck' basée sur la première lettre de la cabine
#data['CabinDeck'] = data['Cabin'].astype(str).str[0].astype('category').cat.codes
#data = data.drop('Cabin', axis=1)  # suppression de la colonne Cabin originale car redondante avec CabinDeck

# recherche de NaN dans le dataset
nan_columns = data.columns[data.isna().any()].tolist()
if nan_columns:
    print("Colonnes avec des valeurs manquantes :", nan_columns)
else:
    print("Aucune valeur manquante dans le dataset.")


print()


# entrainement du modele en utiliassnt les données du fichier train.csv. le fichier test.csv sera utilisé pour tester le modèle.
X_train = data.drop('Transported', axis=1)
y_train = data['Transported']

print("Données préparées pour l'entraînement.")

# Split des données en ensembles d'entraînement et de validation
X_train, X_val, y_train, y_val = train_test_split(X_train, y_train, test_size=0.2, random_state=42)


# ============================================================================
# CHOIX DU MODÈLE À UTILISER
# ============================================================================
# Décommentez la ligne correspondant au modèle que vous souhaitez utiliser :

# Option 1 : Random Forest
#result = train_random_forest(X_train, y_train, X_val, y_val)

# Option 2 : Gradient Boosting (BDT)
result = train_gradient_boosting(X_train, y_train, X_val, y_val)

# Option 3 : SVM
#result = train_svm(X_train, y_train, X_val, y_val)

# Sauvegarde du modèle entraîné
save_model(result)


