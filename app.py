from flask import Flask, render_template, request, jsonify
import joblib
import os
import pandas as pd
import numpy as np
import json
from pathlib import Path

app = Flask(__name__)

# Configuration
ARTIFACT_DIR = "artifacts"
UPLOAD_FOLDER = "uploads"
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Chargement des modèles au démarrage
models = {}
preprocess = None
kmeans = None
feature_columns = None


def _infer_feature_columns_from_preprocess(preproc) -> list:
    """Try to infer the original input column names used to fit the ColumnTransformer.
    Returns a list of column names or None if unavailable."""
    try:
        # Preferred: sklearn stores feature_names_in_ when fit on DataFrame
        fni = getattr(preproc, "feature_names_in_", None)
        if fni is not None:
            return list(fni)

        cols = []
        # Fallback: inspect transformers_ to collect column selectors
        transformers = getattr(preproc, "transformers_", None)
        if transformers is None:
            return None

        for name, transformer, selector in transformers:
            if selector is None:
                continue
            if selector == "drop" or selector == "passthrough":
                continue
            # If selector is a list/tuple of column names
            if isinstance(selector, (list, tuple)):
                cols.extend(list(selector))
            else:
                try:
                    # try to iterate (e.g., numpy array)
                    for c in selector:
                        cols.append(c)
                except Exception:
                    # unknown selector type
                    continue

        # unique preserving order
        seen = set()
        out = []
        for c in cols:
            if c not in seen:
                seen.add(c)
                out.append(c)
        return out if out else None
    except Exception:
        return None


def _align_input_df(X_row: pd.DataFrame) -> pd.DataFrame:
    """Ensure X_row contains all expected columns (adding NaN for missing ones)
    and reorders columns to match the expected feature order when available."""
    global feature_columns, preprocess
    if feature_columns:
        for c in feature_columns:
            if c not in X_row.columns:
                X_row[c] = np.nan
        return X_row.reindex(columns=feature_columns)

    # If feature_columns unknown, try to use preprocess.feature_names_in_
    try:
        fni = getattr(preprocess, "feature_names_in_", None)
        if fni is not None:
            for c in fni:
                if c not in X_row.columns:
                    X_row[c] = np.nan
            return X_row.reindex(columns=list(fni))
    except Exception:
        pass

    return X_row

def load_models():
    global models, preprocess, kmeans, feature_columns
    try:
        if os.path.exists(os.path.join(ARTIFACT_DIR, "ridge_reg.joblib")):
            models["ridge_reg"] = joblib.load(os.path.join(ARTIFACT_DIR, "ridge_reg.joblib"))
        if os.path.exists(os.path.join(ARTIFACT_DIR, "rf_reg.joblib")):
            models["rf_reg"] = joblib.load(os.path.join(ARTIFACT_DIR, "rf_reg.joblib"))
        
        preprocess = joblib.load(os.path.join(ARTIFACT_DIR, "preprocess.joblib"))
        kmeans = joblib.load(os.path.join(ARTIFACT_DIR, "kmeans.joblib"))
        # infer expected input columns used during preprocessing
        feature_columns = _infer_feature_columns_from_preprocess(preprocess)
        if feature_columns:
            print(f"✓ Detected feature columns ({len(feature_columns)}): {feature_columns[:8]}{'...' if len(feature_columns)>8 else ''}")
        else:
            print("i: feature columns not detected from preprocess; will try fallback alignment at runtime.")
        
        # Charger les classifieurs
        for fname in os.listdir(ARTIFACT_DIR):
            if fname.startswith("clf__") and fname.endswith(".joblib"):
                model_name = fname[:-7]  # Remove .joblib
                models[model_name] = joblib.load(os.path.join(ARTIFACT_DIR, fname))
        
        print("✓ Modèles chargés avec succès")
        return True
    except Exception as e:
        print(f"✗ Erreur lors du chargement des modèles: {e}")
        return False

# Chargement au démarrage
load_models()

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        data = request.get_json()
        
        # Créer un DataFrame avec les données d'entrée
        patient_data = data.get('patient', {})
        X_row = pd.DataFrame([patient_data])
        # Align input columns to what the preprocess expects (fill missing with NaN)
        X_row = _align_input_df(X_row)
        
        # Résultats
        results = {
            'success': True,
            'input': patient_data,
            'predictions': {}
        }
        
        # Prédictions de segmentation
        if kmeans and preprocess:
            Xt = preprocess.transform(X_row)
            segment_id = int(kmeans.predict(Xt)[0])
            results['predictions']['segment_id'] = segment_id
        
        # Prédictions de régression
        if 'ridge_reg' in models:
            pred = models['ridge_reg'].predict(X_row)[0]
            results['predictions']['ridge_reco'] = {
                'target_sodium_mg_per_day': float(pred[0]),
                'target_added_sugars_g_per_day': float(pred[1]),
                'target_water_ml_per_day': float(pred[2])
            }
        
        if 'rf_reg' in models:
            pred = models['rf_reg'].predict(X_row)[0]
            results['predictions']['rf_reco'] = {
                'target_sodium_mg_per_day': float(pred[0]),
                'target_added_sugars_g_per_day': float(pred[1]),
                'target_water_ml_per_day': float(pred[2])
            }
        
        # Prédictions de classification
        for key, model in models.items():
            if key.startswith('clf__'):
                try:
                    pred = model.predict(X_row)[0]
                    results['predictions'][key] = str(pred)
                except:
                    pass
        
        return jsonify(results)
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/batch-predict', methods=['POST'])
def batch_predict():
    try:
        # Charger le fichier CSV
        file = request.files.get('file')
        if not file:
            return jsonify({'success': False, 'error': 'Aucun fichier fourni'}), 400
        
        # Lire le CSV
        df = pd.read_csv(file)
        results_list = []
        
        for idx, row in df.iterrows():
            patient_data = row.to_dict()
            X_row = pd.DataFrame([patient_data])
            X_row = _align_input_df(X_row)
            
            result = {'row': idx, 'input': patient_data, 'predictions': {}}
            
            # Prédictions
            if kmeans and preprocess:
                try:
                    Xt = preprocess.transform(X_row)
                    result['predictions']['segment_id'] = int(kmeans.predict(Xt)[0])
                except:
                    result['predictions']['segment_id'] = None
            
            if 'ridge_reg' in models:
                try:
                    pred = models['ridge_reg'].predict(X_row)[0]
                    result['predictions']['ridge_reco'] = {
                        'target_sodium_mg_per_day': float(pred[0]),
                        'target_added_sugars_g_per_day': float(pred[1]),
                        'target_water_ml_per_day': float(pred[2])
                    }
                except:
                    pass
            
            results_list.append(result)
        
        return jsonify({
            'success': True,
            'total_rows': len(results_list),
            'results': results_list
        })
    
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 400

@app.route('/api/models-info', methods=['GET'])
def models_info():
    info = {
        'models_loaded': len(models) > 0,
        'available_models': list(models.keys()),
        'preprocessing_loaded': preprocess is not None,
        'clustering_loaded': kmeans is not None
    }
    return jsonify(info)

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
