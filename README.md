# Smart Retail & Customer Intelligence System
AIE323 Data Mining project on the UCI Online Retail II dataset: cleaning, EDA, RFM + K-Means/Hierarchical segmentation,
Apriori/FP-Growth rules, a rule-based recommender, a Streamlit dashboard, a rule-based data-mining assistant and a What-If simulator.

## Quickest way: one command from the raw dataset
1. Download `online+retail+ii.zip` from https://archive.ics.uci.edu/dataset/502/online+retail+ii and unzip it (you get `online_retail_II.xlsx`).
2. `pip install -r requirements.txt`
3. `python build_all.py --data path/to/online_retail_II.xlsx`  (about 5-15 minutes; reading the Excel file is the slow part)
   It cleans the data, mines everything, saves all result files and writes **Smart-Retail-FINAL.zip**.
4. `python -m streamlit run app.py`

## Run the dashboard in VS Code (if you already have the result files)
1. Open this folder in VS Code and open a terminal (Ctrl+`).
2. `python -m venv .venv` then activate it (Windows: `.venv\Scripts\activate`, Mac/Linux: `source .venv/bin/activate`).
3. `pip install -r requirements.txt`
4. Put the files the notebook saved into the project (download the `data/processed/` and `models/` folders from Colab):
   `data/processed/` (csv files, `eda/` folder, `basket_matrix.npz`) and `models/` (`*.joblib`, `rfm_config.json`).
5. `streamlit run app.py`  → opens http://localhost:8501

The app never reads the raw dataset and never retrains; it loads the small saved results.
If a file is missing the app tells you which one.

## Tests
`python tests/test_app_smoke.py` renders every page on synthetic data (no real dataset needed).
Other tests: `python tests/test_stage1_loading.py` … `test_stage7_recommendations.py`.

## Pages
Overview · Sales analytics (13 charts) · Customer segments (+ predict a new customer) · Product recommendations ·
Evaluation & insights · Data mining assistant · What-If simulator · About & limitations
