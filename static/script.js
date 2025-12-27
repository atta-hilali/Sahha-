// Sélecteurs DOM
const tabButtons = document.querySelectorAll('.tab-btn');
const tabContents = document.querySelectorAll('.tab-content');
const predictBtn = document.getElementById('predict-btn');
const resetBtn = document.getElementById('reset-btn');
const patientForm = document.getElementById('patient-form');
const resultsContainer = document.getElementById('results-container');
const resultsContent = document.getElementById('results-content');
const modelsStatus = document.getElementById('models-status');
const loadingDiv = document.getElementById('loading');

// Batch
const uploadArea = document.getElementById('upload-area');
const fileInput = document.getElementById('file-input');
const uploadBtn = document.getElementById('upload-btn');
const batchResultsContainer = document.getElementById('batch-results-container');
const batchResultsContent = document.getElementById('batch-results-content');
const exportBtn = document.getElementById('export-btn');

let batchResults = null;

// Charger les informations des modèles au démarrage
document.addEventListener('DOMContentLoaded', () => {
    loadModelsInfo();
});

// Charger les informations des modèles
async function loadModelsInfo() {
    try {
        const response = await fetch('/api/models-info');
        const data = await response.json();
        
        if (data.models_loaded) {
            modelsStatus.innerHTML = '✓ Modèles chargés';
            modelsStatus.classList.add('loaded');
        } else {
            modelsStatus.innerHTML = '✗ Modèles non disponibles';
            modelsStatus.classList.add('error');
        }
        
        // Afficher les modèles disponibles dans l'onglet info
        const modelsList = document.getElementById('models-list');
        if (modelsList) {
            data.available_models.forEach(model => {
                const li = document.createElement('li');
                li.textContent = `✓ ${model}`;
                modelsList.appendChild(li);
            });
        }
    } catch (error) {
        console.error('Erreur lors du chargement des infos:', error);
        modelsStatus.innerHTML = '✗ Erreur de connexion';
        modelsStatus.classList.add('error');
    }
}

// Navigation Tabs
tabButtons.forEach(button => {
    button.addEventListener('click', () => {
        // Désactiver tous les onglets
        tabButtons.forEach(btn => btn.classList.remove('active'));
        tabContents.forEach(content => content.classList.remove('active'));
        
        // Activer l'onglet sélectionné
        button.classList.add('active');
        const tabName = button.getAttribute('data-tab');
        document.getElementById(tabName).classList.add('active');
    });
});

// Bouton Prédire
predictBtn.addEventListener('click', async () => {
    await makePrediction();
});

// Bouton Réinitialiser
resetBtn.addEventListener('click', () => {
    patientForm.reset();
    resultsContainer.classList.add('results-hidden');
});

// Fonction de prédiction
async function makePrediction() {
    const formData = new FormData(patientForm);
    const patient = Object.fromEntries(formData);
    
    // Convertir les valeurs en nombres
    Object.keys(patient).forEach(key => {
        if (!isNaN(patient[key]) && patient[key] !== '') {
            patient[key] = parseFloat(patient[key]);
        }
    });
    
    loadingDiv.style.display = 'block';
    resultsContent.innerHTML = '';
    resultsContainer.classList.remove('results-hidden');
    
    try {
        const response = await fetch('/api/predict', {
            method: 'POST',
            headers: {
                'Content-Type': 'application/json'
            },
            body: JSON.stringify({ patient })
        });
        
        const data = await response.json();
        
        if (data.success) {
            displayResults(data);
        } else {
            resultsContent.innerHTML = `<div class="alert alert-error">Erreur: ${data.error}</div>`;
        }
    } catch (error) {
        resultsContent.innerHTML = `<div class="alert alert-error">Erreur: ${error.message}</div>`;
    } finally {
        loadingDiv.style.display = 'none';
    }
}

// Afficher les résultats de prédiction
function displayResults(data) {
    let html = '<div class="alert alert-success">✓ Prédictions générées avec succès</div>';
    
    const pred = data.predictions;
    
    // Segmentation
    if (pred.segment_id !== undefined) {
        html += `
            <div class="result-section">
                <h4>Segmentation</h4>
                <div class="result-item">
                    <span class="result-key">Segment ID:</span>
                    <span class="result-value">${pred.segment_id}</span>
                </div>
            </div>
        `;
    }
    
    // Ridge Regression
    if (pred.ridge_reco) {
        html += `
            <div class="result-section">
                <h4>Recommandations (Ridge)</h4>
                <div class="result-item">
                    <span class="result-key">Sodium (mg/jour):</span>
                    <span class="result-value">${Math.round(pred.ridge_reco.target_sodium_mg_per_day)}</span>
                </div>
                <div class="result-item">
                    <span class="result-key">Sucres ajoutés (g/jour):</span>
                    <span class="result-value">${Math.round(pred.ridge_reco.target_added_sugars_g_per_day)}</span>
                </div>
                <div class="result-item">
                    <span class="result-key">Eau (ml/jour):</span>
                    <span class="result-value">${Math.round(pred.ridge_reco.target_water_ml_per_day)}</span>
                </div>
            </div>
        `;
    }
    
    // Random Forest Regression
    if (pred.rf_reco) {
        html += `
            <div class="result-section">
                <h4>Recommandations (RandomForest)</h4>
                <div class="result-item">
                    <span class="result-key">Sodium (mg/jour):</span>
                    <span class="result-value">${Math.round(pred.rf_reco.target_sodium_mg_per_day)}</span>
                </div>
                <div class="result-item">
                    <span class="result-key">Sucres ajoutés (g/jour):</span>
                    <span class="result-value">${Math.round(pred.rf_reco.target_added_sugars_g_per_day)}</span>
                </div>
                <div class="result-item">
                    <span class="result-key">Eau (ml/jour):</span>
                    <span class="result-value">${Math.round(pred.rf_reco.target_water_ml_per_day)}</span>
                </div>
            </div>
        `;
    }
    
    // Classification
    const clf_keys = Object.keys(pred).filter(key => key.startsWith('clf__'));
    if (clf_keys.length > 0) {
        html += '<div class="result-section"><h4>Classification</h4>';
        clf_keys.forEach(key => {
            const displayKey = key.replace('clf__', '').replace(/__/g, ' - ');
            html += `
                <div class="result-item">
                    <span class="result-key">${displayKey}:</span>
                    <span class="result-value">${pred[key]}</span>
                </div>
            `;
        });
        html += '</div>';
    }
    
    resultsContent.innerHTML = html;
}

// Drag & Drop pour upload
uploadArea.addEventListener('click', () => {
    fileInput.click();
});

uploadArea.addEventListener('dragover', (e) => {
    e.preventDefault();
    uploadArea.classList.add('drag-over');
});

uploadArea.addEventListener('dragleave', () => {
    uploadArea.classList.remove('drag-over');
});

uploadArea.addEventListener('drop', (e) => {
    e.preventDefault();
    uploadArea.classList.remove('drag-over');
    fileInput.files = e.dataTransfer.files;
});

fileInput.addEventListener('change', () => {
    if (fileInput.files.length > 0) {
        uploadArea.innerHTML = `<p>✓ Fichier sélectionné: ${fileInput.files[0].name}</p>`;
    }
});

uploadBtn.addEventListener('click', async () => {
    if (!fileInput.files.length) {
        alert('Veuillez sélectionner un fichier CSV');
        return;
    }
    
    const formData = new FormData();
    formData.append('file', fileInput.files[0]);
    
    uploadBtn.disabled = true;
    uploadBtn.textContent = 'Traitement...';
    batchResultsContainer.classList.remove('results-hidden');
    batchResultsContent.innerHTML = '<p>Traitement en cours...</p>';
    
    try {
        const response = await fetch('/api/batch-predict', {
            method: 'POST',
            body: formData
        });
        
        const data = await response.json();
        
        if (data.success) {
            batchResults = data;
            displayBatchResults(data);
        } else {
            batchResultsContent.innerHTML = `<div class="alert alert-error">Erreur: ${data.error}</div>`;
        }
    } catch (error) {
        batchResultsContent.innerHTML = `<div class="alert alert-error">Erreur: ${error.message}</div>`;
    } finally {
        uploadBtn.disabled = false;
        uploadBtn.textContent = 'Traiter le fichier';
    }
});

function displayBatchResults(data) {
    document.getElementById('batch-count').textContent = data.total_rows;
    
    let html = `<div class="alert alert-success">✓ ${data.total_rows} lignes traitées avec succès</div>`;
    html += '<table style="width: 100%; border-collapse: collapse; margin-top: 15px;">';
    html += '<thead style="background: #f0f0f0;"><tr><th style="padding: 10px; text-align: left; border: 1px solid #ddd;">Ligne</th><th style="padding: 10px; text-align: left; border: 1px solid #ddd;">Segment</th><th style="padding: 10px; text-align: left; border: 1px solid #ddd;">Sodium (Ridge)</th></tr></thead>';
    html += '<tbody>';
    
    data.results.slice(0, 10).forEach(result => {
        const segment = result.predictions.segment_id || '-';
        const sodium = result.predictions.ridge_reco ? Math.round(result.predictions.ridge_reco.target_sodium_mg_per_day) : '-';
        html += `<tr>
            <td style="padding: 10px; border: 1px solid #ddd;">${result.row}</td>
            <td style="padding: 10px; border: 1px solid #ddd;">${segment}</td>
            <td style="padding: 10px; border: 1px solid #ddd;">${sodium}</td>
        </tr>`;
    });
    
    html += '</tbody></table>';
    if (data.total_rows > 10) {
        html += `<p style="margin-top: 15px; color: #7f8c8d;">... et ${data.total_rows - 10} autres lignes</p>`;
    }
    
    batchResultsContent.innerHTML = html;
}

exportBtn.addEventListener('click', () => {
    if (batchResults) {
        const dataStr = JSON.stringify(batchResults, null, 2);
        const dataBlob = new Blob([dataStr], { type: 'application/json' });
        const url = URL.createObjectURL(dataBlob);
        const link = document.createElement('a');
        link.href = url;
        link.download = 'batch_results.json';
        link.click();
        URL.revokeObjectURL(url);
    }
});
