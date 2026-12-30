# Inclusion financière en Afrique de l'Est : challenge FORCE-N / Zindi

Prédire si une personne possède un compte bancaire au Kenya, au Rwanda, en Tanzanie ou en Ouganda, à partir de données d'enquête (âge, emploi, études, téléphone, etc.).

Projet réalisé pour la [compétition Zindi](https://zindi.world/competitions/competition-de-force-n-sur-l-inclusion-financiere-en-afrique) du programme de formation [FORCE-N](https://force-n.sn/) (Sénégal), en août 2025. Le code d'origine ayant été perdu, les notebooks ont été reconstruits en décembre 2026.

## Résultats

La métrique du challenge est l'erreur absolue moyenne (MAE) : plus elle est basse, mieux c'est. Les scores viennent d'une validation croisée à 5 plis, **pas du classement Zindi**.

| Modèle | MAE | AUC | Titulaires repérés |
|---|---|---|---|
| Répondre « pas de compte » partout | 0,141 | 0,500 | 0 % |
| Régression logistique | 0,115 | 0,852 | 34 % |
| Random Forest | 0,113 | 0,863 | 32 % |
| **Boosting (retenu)** | **0,111** | **0,864** | **36 %** |

## Ce qu'on en retient

- **Le téléphone et le niveau d'études** sont les variables les plus utiles au modèle, devant le pays et l'emploi.
- **Il faut soumettre des 0/1.** Avec la MAE, une probabilité brute est pénalisée : le boosting passe de 0,169 à 0,111 après arrondi.
- **Rééquilibrer les classes dégrade la MAE.** Le Random Forest repère alors 74 % des titulaires, mais sa MAE monte à 0,198.

## Limites

- Le modèle retenu manque environ deux titulaires sur trois. Pour un usage réel, il faudrait choisir un autre seuil, selon le coût de chaque erreur.
- L'erreur varie selon le pays : 0,189 au Kenya, contre 0,065 en Tanzanie.
- Les données datent de 2016 à 2018, et les liens observés ne sont pas des causes.

## Contenu

| Fichier | Rôle |
|---|---|
| `inclusion_financiere.ipynb` | Analyse complète : **à lire en premier** |
| `linear_reg.ipynb` | Régression logistique et ses coefficients |
| `rando_forest.ipynb` | Random Forest et effet du rééquilibrage |
| `commun.py` | Préparation des données, évaluation, soumission |
| `Train.csv`, `Test.csv` | Données du challenge |
| `submission_boosting.csv` | Nouvelle soumission, en 0/1 |
| `SubmissionFile.csv`, `SubmissionFile_RandomForest.csv` | Soumissions d'août 2025, en probabilités |

## Reproduire

Avec Python 3.11 ou plus récent :

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows
# source .venv/bin/activate     # macOS / Linux
pip install -r requirements.txt
```

Ouvrez ensuite `inclusion_financiere.ipynb` dans VS Code, choisissez l'environnement `.venv` et exécutez toutes les cellules.
