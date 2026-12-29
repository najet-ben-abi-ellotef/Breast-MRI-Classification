# Breast MRI Classification — ACR2, ACR3, ACR4, ACR5

**Academic Research Project | Deep Learning | CNN-LSTM | ResNet18 | Grad-CAM**

## 1. Présentation du projet

Ce projet porte sur la classification automatique de séquences d'images IRM mammaires en quatre catégories ACR :

- ACR2
- ACR3
- ACR4
- ACR5

L'objectif est d'étudier et de comparer plusieurs architectures de Deep Learning capables d'exploiter les informations spatiales et temporelles des séquences IRM.

Ce projet est réalisé dans un cadre académique et expérimental. Il ne constitue pas un dispositif médical et ne remplace pas l'interprétation d'un radiologue.

## 2. Technologies utilisées

- Python 3.12
- TensorFlow / Keras
- CNN et LSTM
- ResNet18 pré-entraîné
- Scikit-learn
- NumPy et Pandas
- Matplotlib et Seaborn
- Streamlit
- Grad-CAM pour l'explicabilité

## 3. Dataset

Le dataset contient :
- 1 491 séquences IRM complètes.
- 36 patients.
- 8 phases par séquence, de W0 à W7.
- 4 classes : ACR2, ACR3, ACR4 et ACR5.

Chaque séquence est représentée par un tableau NumPy de forme :

`(8, 311, 227, 1)`

Les données sont normalisées et redimensionnées.

### Répartition des données

La séparation est effectuée au niveau des patients afin de limiter les risques de fuite de données (*data leakage*).

| Ensemble | Séquences | Patients |
|---|---:|---:|
| Train | 1 026 | 23 |
| Validation | 266 | 5 |
| Test | 199 | 6 |
| **Total** | **1 491** | **36** |

## 4. Architectures étudiées

Trois familles d'approches ont été explorées :

### CNN-LSTM

Plusieurs configurations ont été expérimentées :

- CNN-LSTM V1 : architecture initiale.
- CNN-LSTM V2 : architecture améliorée.
- CNN-LSTM V3 : architecture plus légère avec régularisation.
- CNN-LSTM Weighted : expérience avec calcul de poids de classes.

### Transfer Learning — ResNet18

Un ResNet18 pré-entraîné sur ImageNet a été adapté à la classification des quatre classes ACR.

Une expérience de fine-tuning a également été réalisée.

## 5. Comparaison des résultats

### Résultats sur validation

| Modèle | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| CNN-LSTM V1 | 33.83 % | 12.64 % | 17.11 % |
| CNN-LSTM V2 | **52.63 %** | **42.96 %** | **49.91 %** |
| CNN-LSTM V3 | 39.47 % | 33.86 % | 36.57 % |
| ResNet18 Fine-tuned | 24.81 % | 20.45 % | 22.84 % |

Le CNN-LSTM V2 obtient les meilleurs résultats sur l'ensemble de validation. Il a donc été retenu pour l'application de démonstration.

### Résultats sur test

| Modèle | Accuracy | Macro-F1 | Weighted-F1 |
|---|---:|---:|---:|
| CNN-LSTM V1 | 28.14 % | 10.98 % | 12.36 % |
| CNN-LSTM V2 | 16.08 % | 11.64 % | 10.86 % |
| CNN-LSTM V3 | 17.09 % | 14.60 % | 14.44 % |
| ResNet18 Fine-tuned | **33.67 %** | **24.79 %** | **24.91 %** |

Les résultats sur test montrent une généralisation limitée. Les performances sont particulièrement faibles pour certaines classes, ce qui souligne les difficultés liées à la classification multiclasses et à la taille du dataset.

Le modèle retenu pour l'application reste le CNN-LSTM V2, sélectionné sur la validation et non sur les résultats du test.

## 6. Explicabilité avec Grad-CAM

Grad-CAM est utilisé pour visualiser les régions des images qui contribuent aux prédictions du modèle.

Deux exemples sont étudiés :
- Une prédiction correcte.
- Une prédiction incorrecte : vraie classe ACR2, classe prédite ACR3.

Les cartes de chaleur sont générées pour les huit phases IRM.

**Important :** Grad-CAM explique les contributions des caractéristiques visuelles à la décision du modèle. Il ne constitue pas une détection de lésion ni une preuve de pathologie.

## 7. Application Streamlit

L'application permet de :

1. Charger une séquence IRM au format `.npy`.
2. Vérifier la forme de la séquence.
3. Visualiser les huit phases.
4. Lancer la classification avec CNN-LSTM V2.
5. Afficher la classe prédite et les scores des quatre classes.
6. Générer et visualiser les cartes Grad-CAM.
7. Présenter une explication visuelle de la prédiction.

L'application utilise les modèles sauvegardés et ne réalise aucun nouvel entraînement.

## 8. Structure du projet

```text
Breast_MRI_Classification/
│
├── data/
│   ├── raw/
│   └── processed/
│       ├── preprocessed_sequences/
│       │   ├── train/
│       │   ├── validation/
│       │   └── test/
│       └── split_manifest.csv
│
├── models/
│   ├── best_cnn_lstm.keras
│   ├── best_cnn_lstm_v2.keras
│   ├── best_cnn_lstm_v3.keras
│   ├── best_cnn_lstm_weighted.keras
│   ├── best_resnet18.keras
│   └── best_resnet18_finetuned.keras
│
├── notebooks/
│   └── 01_data_exploration.ipynb
│
├── reports/
│   ├── confusion_matrix_cnn_lstm_v1.png
│   ├── confusion_matrix_cnn_lstm_v2.png
│   ├── confusion_matrix_cnn_lstm_v2_test.png
│   ├── confusion_matrix_cnn_lstm_v3.png
│   ├── confusion_matrix_resnet18_fine_tuned.png
│   ├── gradcam_comparison.png
│   ├── gradcam_incorrect_true_class.png
│   ├── gradcam_incorrect_predicted_negative.png
│   ├── training_curves.png
│   ├── model_comparison.csv
│   ├── model_comparison_test.csv
│   ├── cnn_lstm_v3_results.json
│   └── resnet18_finetuned_test_results.json
│
├── app.py
├── requirements.txt
└── README.md
```

## 9. Installation et exécution

Cloner ou récupérer le projet, puis créer un environnement virtuel :

```bash
python -m venv .venv
```

Activer l'environnement sous Windows :

```powershell
.venv\Scripts\Activate.ps1
```

Installer les dépendances :

```bash
pip install -r requirements.txt
```

Lancer l'application :

```bash
streamlit run app.py
```

L'application sera accessible à l'adresse :

`http://localhost:8501`

## 10. Limites et perspectives

Les principales limites identifiées sont :

- Nombre limité de patients.
- Déséquilibre entre certaines classes.
- Généralisation insuffisante sur le jeu de test.
- Difficulté à distinguer certaines catégories ACR.
- Les cartes Grad-CAM ne fournissent pas une localisation médicale validée.

Les perspectives d'amélioration comprennent :

- Augmenter la diversité du dataset.
- Étudier des stratégies de rééquilibrage des classes.
- Améliorer la généralisation des architectures.
- Explorer d'autres méthodes d'explicabilité.
- Effectuer une validation externe sur des données indépendantes.

## 11. Avertissement

Ce projet est exclusivement destiné à la recherche et à l'apprentissage académique. Les prédictions et probabilités produites par le modèle ne doivent pas être utilisées pour prendre une décision médicale.