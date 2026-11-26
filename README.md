# YouTube Ad Recommender — CS306 Mini Project

A complete educational prototype for personalized advertisement category ranking using manually implemented ML algorithms.

## 1. Important dataset note
The included dataset is generated synthetically by `src/data_generator.py` (18,000 impressions, seed 42). It is **not actual YouTube data**. The generated features are deliberately human-readable and match the application inputs. The report must disclose this.

Public reference datasets:
- [Avazu CTR Prediction](https://www.kaggle.com/c/avazu-ctr-prediction/data): real mobile-ad click logs, but fields are anonymized and it is large.
- [Criteo Display Advertising](https://www.kaggle.com/c/criteo-display-ad-challenge): real display-ad click labels with anonymized features.

Neither dataset directly contains the complete YouTube-specific feature schema used in this demonstration. Avazu is an optional future adaptation, not silently merged into the synthetic dataset.

## 2. Run on Windows
1. Install Python 3.10 or newer.
2. Extract the ZIP.
3. Open PowerShell in the extracted folder.
4. Create and activate a virtual environment:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
streamlit run app.py
```

The browser opens the app. Alternatively, double-click `run.bat`.

If PowerShell blocks activation, use:
```powershell
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m streamlit run app.py
```

## 3. Generate the CSV separately
From the project root:
```powershell
python -m src.data_generator
```
This creates `data/youtube_ad_impressions.csv`.

## 4. Algorithms
- Logistic Regression: manually implemented batch gradient descent.
- KNN and distance-weighted KNN: manual Euclidean distance, majority voting and inverse-distance weighted voting. Both are compared in the app.
- Gaussian Naive Bayes: manual class-conditional Gaussian likelihood.
- CART: manual binary tree using Gini impurity and threshold search.
- MLP: manual forward pass, sigmoid output, tanh hidden layer and backpropagation.
- K-Means: manual iterative centroid clustering.
- PCA: manual covariance matrix and eigen-decomposition.

NumPy is used for numerical operations. Pandas is used for tabular data and one-hot encoding. Streamlit and Matplotlib are used for the app and charts. No scikit-learn, TensorFlow, PyTorch or ready-made ML estimators are used.

## 5. Evaluation
A shuffled stratified 80/20 holdout split is used. One-hot columns are fitted on the training data. Logistic Regression, MLP and both KNN variants scale all encoded features using their own training statistics. KNN uses 3,500 training records, CART 6,500, and the other classifiers 14,400. PCA standardizes its 1,200-row exploratory sample. Metrics use average ranks for tied ROC-AUC scores. The app includes majority and preference-match baselines, ROC curves, cluster summaries and a simulated ranking evaluation on 300 held-out profiles. The ranking proxy uses the noise-free synthetic generator, not real CTR.

To regenerate every exported CSV and plot:
```powershell
python train_evaluate.py
python sanity_check.py
```
The report PDF and editable LaTeX source are in `report/`. Rebuild the report after changing the experiment; the included PDF describes the supplied outputs.

## 6. Academic integrity and interpretation
The synthetic label is generated from a transparent probabilistic rule. Consequently, model scores measure how well models recover that synthetic pattern; they do not establish real-world YouTube CTR. Do not claim the dataset is collected from YouTube or that the app is affiliated with YouTube.

## 7. Suggested viva explanation
Each row is an ad impression. The target is `clicked` (0 or 1). For a given user profile, the system creates eight candidate impressions (one per ad category), predicts each click score using the selected model, and sorts categories by score. Logistic Regression is the primary model because click prediction is a binary classification problem and its coefficients are comparatively interpretable.
