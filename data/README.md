# Data folder

The raw dataset is **not stored in GitHub** (too large).

## Dataset
UCI *Online Retail II* — https://archive.ics.uci.edu/dataset/502/online+retail+ii
(transactions of a UK online gift retailer, 01/12/2009 – 09/12/2011).

## How to get it
1. **Automatic:** the notebook downloads it into this folder.
2. **Manual:** download `online+retail+ii.zip` from the link above, unzip it, and put
   `online_retail_II.xlsx` in this folder (or upload it in the Colab upload cell).

## Processed files (created by the notebook, small enough for GitHub)
Saved in `data/processed/` from Stage 2 onwards (cleaned data sample/aggregates, RFM table, rules).
The Streamlit app reads ONLY these processed files and `models/`, never the raw Excel file.
