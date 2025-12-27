# 🏥 MedNutri Flask Interface

Interface web Flask pour faire des prédictions avec les modèles ML MedNutri Pipeline.

## 📋 Fonctionnalités

- ✅ **Prédictions individuelles** : Entrez les données d'un patient et obtenez des recommandations nutritionnelles
- ✅ **Batch Processing** : Téléchargez un CSV avec plusieurs patients pour traiter en masse
- ✅ **Segmentation** : Classification automatique en segments de profils patients
- ✅ **Export JSON** : Téléchargez les résultats du batch en JSON
- ✅ **Interface moderne** : Design propre et responsif

## 🚀 Installation

### 1. Installer les dépendances

```bash
pip install -r requirements_flask.txt
```

### 2. Préparer les artefacts

Assurez-vous que vos modèles ML sont bien exportés dans le dossier `artifacts/`:
- `ridge_reg.joblib`
- `rf_reg.joblib`
- `preprocess.joblib`
- `kmeans.joblib`
- `clf__*.joblib` (classifieurs)

Ces fichiers doivent être générés par le notebook `MedNutri_ML_Pipeline.ipynb`.

## 🏃 Lancer l'application

```bash
python app.py
```

L'application sera accessible à : **http://localhost:5000**

## 📝 Utilisation

### Prédiction Simple

1. Allez à l'onglet **"Prédiction Simple"**
2. Remplissez les informations du patient
3. Cliquez sur **"Prédire"**
4. Les résultats s'affichent avec :
   - Segment de profil (clustering)
   - Recommandations nutritionnelles (Ridge)
   - Recommandations nutritionnelles (RandomForest)
   - Classifications (niveau de risque, etc.)

### Batch Processing

1. Allez à l'onglet **"Batch Upload"**
2. Téléchargez un fichier CSV avec vos patients
3. Cliquez sur **"Traiter le fichier"**
4. Visualisez les résultats
5. Cliquez sur **"Télécharger JSON"** pour exporter

### Format du CSV

```csv
age,sex,height_cm,weight_kg,bmi,disease_main,sbp,hba1c,egfr,diuretic,salt_intake_self,sugary_drinks
55,F,165,78,28.7,hypertension,150,6.2,65,1,high,medium
65,M,175,85,27.6,diabetes,160,7.5,55,0,medium,daily
45,F,160,70,27.3,none,120,5.5,90,0,low,never
```

## 📊 Réponse API

### Single Prediction

```json
{
  "success": true,
  "input": {
    "age": 55,
    "sex": "F",
    ...
  },
  "predictions": {
    "segment_id": 2,
    "ridge_reco": {
      "target_sodium_mg_per_day": 2000,
      "target_added_sugars_g_per_day": 25,
      "target_water_ml_per_day": 2500
    },
    "rf_reco": { ... },
    "clf__target_risk_level__logreg": "low"
  }
}
```

## 🔧 Routes API

| Route | Méthode | Description |
|-------|---------|-------------|
| `/` | GET | Interface web |
| `/api/predict` | POST | Prédiction simple |
| `/api/batch-predict` | POST | Batch prediction |
| `/api/models-info` | GET | Infos sur les modèles chargés |

## 📁 Structure

```
Scripts/
├── app.py                    # Application Flask principale
├── requirements_flask.txt    # Dépendances
├── MedNutri_ML_Pipeline.ipynb # Notebook ML
├── templates/
│   └── index.html           # Interface web
├── static/
│   ├── style.css            # Styles
│   └── script.js            # JavaScript
├── artifacts/               # Modèles ML (générés par le notebook)
│   ├── ridge_reg.joblib
│   ├── rf_reg.joblib
│   ├── preprocess.joblib
│   ├── kmeans.joblib
│   └── clf__*.joblib
└── Nemo-Data_designer/     # Scripts de préparation données
```

## ⚙️ Configuration

Vous pouvez modifier dans `app.py`:
- Port (par défaut: 5000)
- Dossier des artefacts
- Mode debug (décommenter/commenter `debug=True`)

## 🐛 Troubleshooting

### Erreur: "Modèles non disponibles"
→ Vérifiez que les fichiers `.joblib` existent dans le dossier `artifacts/`

### Erreur: "Module not found"
→ Lancez `pip install -r requirements_flask.txt`

### Erreur lors du batch upload
→ Vérifiez que le CSV contient toutes les colonnes requises

## 📝 Notes

- L'interface supporte le français et l'anglais
- Design responsive pour mobile/tablette
- Pas de base de données, résultats en mémoire
- Export JSON des résultats batch

## 🔒 Sécurité

Pour la production :
- Modifier `debug=False` dans `app.py`
- Utiliser un serveur WSGI (Gunicorn, uWSGI)
- Ajouter une authentification
- Valider strictement les entrées CSV

---

**Créé avec Flask, scikit-learn et ❤️**
