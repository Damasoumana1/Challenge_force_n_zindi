"""Fonctions partagées par les trois notebooks : données, évaluation, soumission."""
from pathlib import Path

import pandas as pd
from sklearn.compose import make_column_transformer
from sklearn.metrics import mean_absolute_error, precision_score, recall_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold, cross_val_predict
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DOSSIER = Path(__file__).resolve().parent
GRAINE = 0
SEUIL = 0.5  # seuil qui minimise la MAE pour une cible 0/1 et des probabilités calibrées

NUMERIQUES = ["household_size", "age_of_respondent"]
# `year` est exclue : chaque pays n'a qu'une seule année d'enquête.
CATEGORIELLES = [
    "country", "location_type", "cellphone_access", "gender_of_respondent",
    "relationship_with_head", "marital_status", "education_level", "job_type",
]
VARIABLES = CATEGORIELLES + NUMERIQUES


def charger():
    """Renvoie (train, test, y), avec y = 1 si la personne a un compte bancaire."""
    train = pd.read_csv(DOSSIER / "Train.csv")
    test = pd.read_csv(DOSSIER / "Test.csv")
    return train, test, train["bank_account"].map({"No": 0, "Yes": 1})


def construire(modele):
    """Ajoute l'encodage au modèle. Il est réappris à chaque pli, donc sans fuite."""
    preparation = make_column_transformer(
        (OneHotEncoder(handle_unknown="ignore", sparse_output=False), CATEGORIELLES),
        (StandardScaler(), NUMERIQUES),
    )
    return make_pipeline(preparation, modele)


def predire_cv(modele, X, y):
    """Probabilités hors pli (validation croisée stratifiée à 5 plis)."""
    plis = StratifiedKFold(5, shuffle=True, random_state=GRAINE)
    return cross_val_predict(
        construire(modele), X[VARIABLES], y, cv=plis, method="predict_proba"
    )[:, 1]


def scores(y, proba):
    """Mesures calculées sur des probabilités hors pli."""
    classe = (proba >= SEUIL).astype(int)
    return {
        "MAE (0/1)": mean_absolute_error(y, classe),
        "MAE (probabilités)": mean_absolute_error(y, proba),
        "AUC": roc_auc_score(y, proba),
        "Précision": precision_score(y, classe, zero_division=0),
        "Rappel": recall_score(y, classe),
    }


def creer_soumission(modele, train, y, test, fichier):
    """Entraîne sur tout le train et écrit une soumission en 0/1."""
    pipeline = construire(modele).fit(train[VARIABLES], y)
    proba = pipeline.predict_proba(test[VARIABLES])[:, 1]
    soumission = pd.DataFrame({
        "ID": test["uniqueid"] + " x " + test["country"],
        "target": (proba >= SEUIL).astype(int),
    })
    assert soumission["ID"].is_unique and len(soumission) == len(test)
    soumission.to_csv(DOSSIER / fichier, index=False)
    return soumission
