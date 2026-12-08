# DiscoverBeer — ARTI405 Beer Recommender

A beer recommendation app built for ARTI405. Pick 3–5 beers you know, rate them 1–5, and DiscoverBeer suggests up to five more beers you are likely to enjoy.

Recommendations come from a matrix factorization model trained on RateBeer reviews. A new user's taste vector is estimated from their ratings, then every beer in the catalog is scored and the top results (excluding the beers you picked) are shown.

## Project files

| File | Purpose |
| --- | --- |
| `app.py` | Streamlit interface (search, rating sliders, recommendations, reset) |
| `BeerModel.ipynb` | Data preparation, train/validation/test split, model training and evaluation |
| `beer_model.joblib` | Trained model (global mean, beer biases, beer latent factors, regularization) |
| `beer_encoder.joblib` | Maps RateBeer beer IDs to model indices |
| `beer_catalog.csv` | Beer names, styles and ABV shown in the app |
| `ratebeer_for_model.zip` | Raw RateBeer review data used by the notebook |
| `requirements.txt` | Python dependencies |

## Setup

Requires Python 3.10 or newer.

```bash
python -m venv .venv
# Windows
.venv\Scripts\activate
# macOS / Linux
source .venv/bin/activate

pip install -r requirements.txt
```

## Run the app

The trained model and catalog are already in the repo, so you can start the app right away:

```bash
streamlit run app.py
```

Then open the local URL Streamlit prints (usually http://localhost:8501).

## Retrain the model (optional)

1. Unzip `ratebeer_for_model.zip` into the project folder so `ratebeer_for_model.xls` sits next to the notebook.
2. Open `BeerModel.ipynb` in Jupyter or VS Code (install `jupyter` or `ipykernel` if you don't have it) and run all cells.
3. The notebook rewrites `beer_model.joblib`, `beer_encoder.joblib` and `beer_catalog.csv`, which the app loads on its next start. It also writes the train/validation/test splits (`*_ratings.csv.gz`, `train_matrix.npz`); these are intermediate files and are not kept in the repo.

## Notes

- Recommendations are estimates based on other reviewers' ratings, not guarantees.
- Part 4 (Streamlit interface and user experience): Ryan Conlon.
