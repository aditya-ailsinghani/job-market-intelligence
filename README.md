# Job Market Intelligence Using NLP and Machine Learning

![Python](https://img.shields.io/badge/Python-3.11-blue)
![XGBoost](https://img.shields.io/badge/XGBoost-salary%20prediction-orange)
![KMeans](https://img.shields.io/badge/K--Means-role%20clustering-purple)
![Sentence Transformers](https://img.shields.io/badge/Sentence%20Transformers-RAG-green)
![DeepSeek](https://img.shields.io/badge/DeepSeek-LLM-red)
![Streamlit](https://img.shields.io/badge/Streamlit-app-brightgreen)
![Postings](https://img.shields.io/badge/Job%20Postings-123%2C000-lightgrey)

The job market is noisy. Candidates do not know which skills actually move salary, how their background compares to market demand, or what separates one role from another. This project ingests 123,000 real LinkedIn job postings and builds a full intelligence pipeline on top: NLP extracts granular technical skills from raw job descriptions, machine learning predicts salaries and explains the key drivers using SHAP, unsupervised clustering segments the market into six meaningful role archetypes, and a RAG system lets you ask natural language career questions and get answers grounded in actual job data — not hallucinations.

> "Built because I was applying to 50 jobs manually and realized I had no real signal on what skills actually matter. So I built a system to find out."

---

## Workflow

![Workflow](images/workflow.png)

---

## Pipeline

Every stage produces named artifacts consumed by the next. Nothing is recomputed downstream — each notebook is independently reproducible.

```
Raw LinkedIn CSV (Kaggle)
        |
01 — Clean, normalize, merge         → postings_cleaned.csv
        |
02 — EDA, aggregate                  → salary_by_*.csv, tableau_ready.csv
        |
03 — NLP skill extraction            → postings_enriched.csv, skill_demand.csv
        |
04 — XGBoost salary prediction       → xgb_model.pkl, shap_importance.csv
        |
05 — K-Means role clustering         → clustered_jobs.csv, cluster_profiles.csv
        |
06 — RAG query interface             → embeddings.npy, rag_sample.csv
        |
07 — Streamlit app                   → live demo
```

---

## Screenshots

### Market Overview
123,336 job postings across 53 states. Key metrics, experience level distribution, and salary progression from $48,000 at internship level to $191,000 at executive level.

![Market Overview](images/MarketOverview.png)

---

### Skill Intelligence
Top in-demand technical skills extracted from raw job descriptions using a custom 72-skill NLP taxonomy. Salary mapped per skill — RAG, PyTorch, and NLP commanding $175,000 to $180,000 median.

![Skill Intelligence](images/Skill_Intelligence.png)

---

### Role Clusters
Six job market archetypes identified via K-Means clustering on binary skill presence. ML/Data Engineer leads at $165,000 median salary, Cloud/DevOps follows at $147,000.

![Role Clusters](images/RoleClusters.png)

---

### AI Query Interface
Natural language questions answered using retrieval-augmented generation grounded in real job posting data. The system cites specific job titles, salaries, and skills — and says so clearly when the data is insufficient.

![AI Query](images/AIQuery2.png)

---

## Technical Highlights

### NLP Skill Extraction Without a Library
Rather than using a pre-trained NER model, a custom 72-skill taxonomy was built from scratch with regex pattern matching and word boundary enforcement. This caught three significant false positives during development — "Scala" matching inside "escalate", "C++" matching inside "success" and "process", and "ML" matching inside common English words — each requiring a targeted fix. The result is a precision-first extraction pipeline that trades some recall for accuracy, which matters when the output feeds downstream ML models.

### SHAP for Salary Explainability
XGBoost was chosen not just for performance but for interpretability. SHAP values reveal that experience level alone accounts for an average $17,000 impact on predicted salary, followed by state at $7,500 and Python skill presence at $2,400. The R² of 0.32 is honest — salary prediction on real-world data is inherently noisy without company name, exact role scope, and negotiation data. The SHAP analysis is more actionable than the metric.

### RAG Without a Framework
The retrieval layer was built without LangChain or any RAG framework. Sentence Transformers generate 384-dimensional embeddings locally at zero API cost. Retrieval runs on pure NumPy cosine similarity — no vector database dependency in production. DeepSeek handles generation with a system prompt enforcing grounded answers only — if the retrieved context does not support the question, the system says so rather than hallucinating.

```python
def retrieve_jobs(query, embedder, embeddings, rag_sample, n=5):
    query_emb = embedder.encode([query])[0]
    norms = np.linalg.norm(embeddings, axis=1)
    query_norm = np.linalg.norm(query_emb)
    similarities = np.dot(embeddings, query_emb) / (norms * query_norm + 1e-9)
    top_indices = similarities.argsort()[::-1][:n]
    return rag_sample.iloc[top_indices]
```

### Pipeline Architecture
Every notebook produces named artifacts consumed by the next stage. Cleaned CSVs feed the NLP notebook. Enriched data feeds both ML notebooks. Saved models, encoders, embeddings, and clustered outputs all feed the Streamlit app. Nothing is recomputed downstream — each stage is independently reproducible.

---

## Key Findings

| Finding | Detail |
|---|---|
| Remote premium | Remote jobs pay $35,000 more at the median — $113,000 vs $77,000 on-site |
| Top salary predictor | Experience level — $17,000 average SHAP impact on predicted salary |
| Highest-paying cluster | ML/Data Engineer at $165,000 median salary |
| Highest-paying skills | RAG, PyTorch, NLP at $175,000 to $180,000 median |
| Most in-demand skills | SQL, Python, AWS across all 123,000 postings |
| Salary transparency | Only 29% of postings disclose salary — limiting but realistic |

---

## Tech Stack

| Layer | Tools |
|---|---|
| Data Engineering | Python, Pandas, NumPy |
| NLP | Regex, Custom Skill Taxonomy (72 skills) |
| Machine Learning | Scikit-learn, XGBoost, SHAP |
| Unsupervised Learning | K-Means Clustering |
| Embeddings | Sentence Transformers (all-MiniLM-L6-v2) |
| RAG / AI | DeepSeek API |
| Dashboard | Streamlit |
| Environment | Google Colab, Google Drive |
| Data Source | Kaggle — LinkedIn Job Postings 2024 |

---

## Project Structure

```
job-market-intelligence/
├── notebooks/
│   ├── 01_data_loading_and_cleaning.ipynb
│   ├── 02_exploratory_data_analysis.ipynb
│   ├── 03_nlp_skill_extraction.ipynb
│   ├── 04_ml_salary_prediction.ipynb
│   ├── 05_ml_role_clustering.ipynb
│   ├── 06_rag_query_interface.ipynb
│   └── 07_streamlit_app.ipynb
├── app/
│   └── app.py
├── data/
│   └── processed/
├── models/
│   ├── xgb_salary_model.pkl
│   ├── kmeans_model.pkl
│   ├── scaler.pkl
│   └── encoders.pkl
├── images/
├── requirements.txt
├── LICENSE
└── README.md
```

---

## Notebooks

| Notebook | What it does |
|---|---|
| 01 — Data Loading and Cleaning | Ingests 5 relational tables, audits nulls, removes outliers, converts timestamps, extracts state from location, merges skill mappings |
| 02 — EDA | Salary distributions by experience and state, top skill categories, remote vs on-site salary gap, Tableau-ready exports |
| 03 — NLP Skill Extraction | Builds 72-skill taxonomy, regex extraction with word boundary matching, debugs false positives, generates skill demand and skill-salary CSVs |
| 04 — ML Salary Prediction | Trains Random Forest and XGBoost, compares on MAE and R², applies SHAP for feature attribution, saves model and encoders |
| 05 — Role Clustering | Builds binary skill matrix, elbow method for k selection, K-Means with k=6, names clusters, generates skill heatmap and salary by cluster |
| 06 — RAG Query Interface | Generates sentence embeddings locally, cosine similarity retrieval, grounded QA pipeline with DeepSeek |
| 07 — Streamlit App | Writes and launches four-page Streamlit app via ngrok in Google Colab |

---

## Setup and Usage

### 1. Clone the repo

```bash
git clone https://github.com/aditya-ailsinghani/job-market-intelligence.git
cd job-market-intelligence
```

### 2. Install dependencies

```bash
pip install -r requirements.txt
```

### 3. Download the data

Raw data is not included due to file size. Download from Kaggle:
[LinkedIn Job Postings 2024](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)

Place the extracted files in `data/raw/`.

### 4. Run the notebooks

Run notebooks 01 through 06 in order to reproduce all processed data and saved models. All notebooks were developed in Google Colab with data stored on Google Drive. If running locally, update the `BASE_PATH` variable in each notebook to point to your local data directory.

### 5. Run the Streamlit app

```bash
streamlit run app/app.py
```

A DeepSeek API key is required for the AI Query Interface. Get one at https://platform.deepseek.com

---

## Data Notes

- Raw dataset is not committed to this repo due to GitHub file size limits — download from [Kaggle](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings)
- `postings_enriched.csv` and `rag_sample.csv` are excluded from the repo for the same reason
- All other processed files, saved models, and embeddings are included and ready to use
- If you only want to run the Streamlit app, the files in `data/processed/` and `models/` are sufficient — no need to rerun the notebooks

---

## License

This project is licensed under the MIT License. See the [LICENSE](LICENSE) file for details.

---

## Connect

**Aditya Ailsinghani**
M.S. Data Science and Engineering — Arizona State University, May 2026

[![LinkedIn](https://img.shields.io/badge/LinkedIn-Connect-blue?logo=linkedin)](https://www.linkedin.com/in/aditya-ailsinghani)
[![Portfolio](https://img.shields.io/badge/Portfolio-Visit-lightgrey?logo=notion)](https://app.notion.com/p/Aditya-Ailsinghani-2e314e3b3c938052b18cd37e56915cd2?source=copy_link&assetsVersion=23.13.20260608.1420)
[![GitHub](https://img.shields.io/badge/GitHub-Follow-black?logo=github)](https://github.com/aditya-ailsinghani)
