# ScruTune — Calibrated, Explainable & Mood-Aware Personalised Song Recommendation System

A two-stage, low-memory AI/ML music recommender web application designed to solve **filter bubbles**, **popularity & crowding-out bias**, and **black-box opacity** in personalised song recommendations.

> **B.Tech CSE Project (2023–2027)** · Bankura Unnayani Institute of Engineering  
> **Guided by:** Prof. Asim Kumar Mahadani

---

## Key Features & Research Contributions

1. **Stage-1 Fast Hybrid Candidate Retrieval (`FAISS` + `TruncatedSVD`)**
   - Combines standardized acoustic mood features (`valence`, `energy`, `danceability`, `tempo`, `acousticness`, `loudness`, `instrumentalness`) with `TF-IDF` metadata vectors (`genre`, `subgenre`, `language`, `artist`, `mood_label`).
   - Uses `faiss.IndexFlatIP` (with automatic `NearestNeighbors` fallback) to avoid $O(N^2)$ similarity matrix RAM spikes on 8 GB laptops.
   - Blends content similarity with `TruncatedSVD` collaborative signals using a cold-start adaptive weight $\alpha = \min(0.45, \text{interactions}/25)$.

2. **Stage-2 Fairness, Calibration & Anti-Bubble Re-Ranking**
   - **KL-Divergence Calibration (Steck, RecSys 2018):** Preserves each listener's true genre and language proportions (preventing dominant genres from crowding out secondary/regional tastes).
   - **Popularity Debiasing:** Surfaces underrepresented long-tail and independent artists (`popularity <= 45`).
   - **Maximal Marginal Relevance (Carbonell & Goldstein, SIGIR 1998):** Exposes a live **Explore vs. Comfort ($\lambda$)** slider to trade off relevance against intra-list diversity.

3. **2D Mood Steering (Russell's Circumplex Model)**
   - Interactive **Valence × Energy** canvas and mood presets (`Energetic`, `Happy`, `Calm`, `Melancholic`, `Focus`) steer recommendations in real time.

4. **Scrutable Explainability & Persistence (`Flask` + `SQLite`)**
   - Every track shows human-readable explanation pills and a feature-attribution breakdown (`Mood`, `Audio`, `Genre/Lang`, `Collab`, `Long-Tail`, `Diversity`).
   - One-click **Like**, **Dislike**, **Play**, **More Like This**, and **Mute Artist** actions persist across sessions in `SQLite`.

---

## Project Architecture

```text
Ai-project/
├── config.py                    # Central paths, feature lists, and hyperparameters
├── run.py                       # Application entrypoint (initializes DB, ML index, Flask server)
├── synopsis.tex                 # Updated B.Tech project synopsis in LaTeX
├── ml/
│   ├── dataset_builder.py       # Generates/loads multilingual + long-tail catalog & seed interactions
│   ├── feature_pipeline.py      # StandardScaler + TF-IDF + FAISS / NearestNeighbors index
│   ├── user_profile.py          # Dynamic user taste vector + 2D mood + target distributions
│   ├── collaborative.py         # TruncatedSVD collaborative scorer & cold-start adaptive alpha
│   ├── reranker.py              # KL-divergence calibration, popularity debiasing, and MMR
│   ├── explainer.py             # Feature-level attribution & explanation pill generator
│   ├── recommender_service.py   # Unified Stage-1 + Stage-2 recommendation service
│   └── evaluate.py              # Held-out offline evaluation & comparison chart generator
├── backend/
│   ├── db.py                    # SQLite persistence layer & demo persona seeding
│   └── app.py                   # Flask REST API & template server
├── frontend/
│   ├── templates/index.html     # Single-page responsive dashboard
│   └── static/
│       ├── css/style.css        # Dark audio-studio theme
│       └── js/app.js            # Interactive Mood Pad, sliders, Chart.js visuals, Web Audio preview
└── tests/
    ├── test_ml_pipeline.py      # ML pipeline unit & integration tests
    └── test_api.py              # Flask API & SQLite persistence tests
```

---

## Quick Start

### 1. Create a Python 3.12 virtual environment & install dependencies
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

### 2. Run the application
```bash
python run.py
```
Open **`http://127.0.0.1:5001`** in your browser. On first launch, `ScruTune` automatically generates the multilingual catalog (`2,400` tracks across 8 languages and 10 genres), initializes `SQLite` with 3 demo user personas, builds the `FAISS` vector index, and computes the offline evaluation benchmark.

### 3. Run the test suite
```bash
pytest -v
```

### 4. Using a custom Kaggle Spotify CSV (Optional)
You can build datasets from an external CSV via `ml.dataset_builder.build_from_csv(path)` before starting the server.

---

## Offline Benchmark Results (`2,400` Tracks · `40` Held-Out Eval Users)

| Model | Precision@10 | NDCG@10 | Intra-List Diversity | Long-Tail Share | Calibration Error ($C_{\mathrm{KL}}$ ↓) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **Baseline Cosine** | 0.0175 | 0.0148 | 0.2807 | 0.3700 | 1.1327 |
| **Cosine + MMR** | 0.0150 | 0.0156 | 0.3403 | 0.3800 | 0.8990 |
| **Calibrated-MMR (Ours)** | 0.0175 | 0.0121 | 0.3397 | **0.7300** | **0.6254** |

Compared to the Cosine Similarity baseline, **Calibrated-MMR** increases Intra-List Diversity by **+21%**, nearly doubles **Long-Tail Discovery** (`0.37` → `0.73`), and reduces **Calibration Error** by **44.8%** (`1.1327` → `0.6254`) without losing Precision@10.
