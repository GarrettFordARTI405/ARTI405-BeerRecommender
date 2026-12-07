# ============================================================
# PART 4 — STREAMLIT INTERFACE AND USER EXPERIENCE
# Assigned to: Ryan Conlon
# ============================================================


# 4.1 IMPORT LIBRARIES AND LOAD SAVED FILES-------------------------------------------------------------
# Import Streamlit and the recommendation function.
import streamlit as st
import joblib
import numpy as np
import pandas as pd
from pathlib import Path

# Load the saved model and beer catalog.
MODEL_PATH = Path("beer_model.joblib")
ENCODER_PATH = Path("beer_encoder.joblib")
CATALOG_PATH = Path("beer_catalog.csv")


@st.cache_resource
def load_artifacts(model_path=MODEL_PATH, encoder_path=ENCODER_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Can't find {model_path}")
    if not encoder_path.exists():
        raise FileNotFoundError(f"Can't find {encoder_path}")
    return joblib.load(model_path), joblib.load(encoder_path)


@st.cache_data
def load_catalog(catalog_path=CATALOG_PATH):
    if not catalog_path.exists():
        raise FileNotFoundError(f"Can't find {catalog_path}")

    df = pd.read_csv(catalog_path)
    for col in ("beer/beerId", "beer/name"):
        if col not in df.columns:
            raise ValueError(f"Missing column in catalog: {col}")

    if "beer/style" not in df.columns:
        df["beer/style"] = None
    if "beer/ABV" not in df.columns:
        df["beer/ABV"] = np.nan

    df = df.drop_duplicates(subset=["beer/beerId"]).copy()
    df["beer_id_str"] = df["beer/beerId"].astype(str)
    return df


# Keep data preparation and model training in BeerModel.ipynb.
def get_recommendations(beer_ids, ratings, model, beer_encoder, beer_catalog, top_n=5):
    ids = np.asarray(beer_ids, dtype=str)
    idx = beer_encoder.transform(ids)
    scores = np.asarray(ratings, dtype=np.float64)

    # Fit user taste numbers from how their ratings compare to usual scores
    resid = scores - model["global_mean"] - model["beer_bias"][idx]
    b_factors = model["beer_factors"][idx]
    reg = model["regularization"] * np.eye(b_factors.shape[1])
    user_vec = np.linalg.solve(b_factors.T @ b_factors + reg, b_factors.T @ resid)

    # Score beers on a 1-5 scale
    preds = np.clip(
        model["global_mean"] + model["beer_bias"] + model["beer_factors"] @ user_vec,
        1.0,
        5.0,
    )

    out = beer_catalog[["beer/beerId", "beer/name", "beer/style", "beer/ABV", "beer_index"]].copy()
    out["predicted_rating"] = preds[out["beer_index"].to_numpy()]

    # Skip beers already picked by the user
    picked = set(ids)
    out = out[~out["beer/beerId"].astype(str).isin(picked)]
    out = out.sort_values("predicted_rating", ascending=False).head(top_n)
    return out[["beer/name", "beer/style", "beer/ABV", "predicted_rating"]]


try:
    model, beer_encoder = load_artifacts()
    catalog_df = load_catalog()
except Exception as err:
    st.error("Unable to load model or catalog files. Run BeerModel.ipynb first.")
    st.caption(str(err))
    st.stop()


# 4.2 APP TITLE AND INSTRUCTIONS-----------------------------------------------------------------------------------
# Display the DiscoverBeer title and a short description.
st.title("DiscoverBeer")
st.write("Browse beers from the catalog and get personalized suggestions.")

# Explain how to select three to five beers and rate them 1–5.
st.write(
    "Pick **3 to 5 beers** from the list below and give each one a rating from **1 to 5** "
    "(1 = low, 5 = high), then click **Get Recommendations**."
)

# Explain that recommendations are estimates, not guarantees.
st.caption(
    "The recommendations are estimates based on your ratings and past reviews, no guarantees that you'll like every beer."
)


# 4.3 BEER SELECTION AND RATING CONTROLS---------------------------------------------------------------------
# Let users search for beers in the catalog.
search_text = st.text_input(
    "Search beers by name or style",
    placeholder="Type a beer name or style (like IPA or Stout)",
    help="Type any keyword to narrow down matching beers.",
)

if "selected_ids" not in st.session_state:
    st.session_state.selected_ids = []
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
if "recs_df" not in st.session_state:
    st.session_state.recs_df = None
if "recs_status" not in st.session_state:
    st.session_state.recs_status = None

catalog_df["option_label"] = (
    catalog_df["beer/name"].astype(str)
    + " ("
    + catalog_df["beer/style"].fillna("Unknown style").astype(str)
    + ")"
)
label_to_id = dict(zip(catalog_df["option_label"], catalog_df["beer_id_str"]))
id_to_row = {row["beer_id_str"]: row for _, row in catalog_df.iterrows()}

filtered_df = catalog_df
if search_text.strip():
    q = search_text.strip().lower()
    filtered_df = catalog_df[
        catalog_df["beer/name"].astype(str).str.lower().str.contains(q, na=False)
        | catalog_df["beer/style"].astype(str).str.lower().str.contains(q, na=False)
    ]

current_labels = [
    id_to_row[bid]["option_label"]
    for bid in st.session_state.selected_ids
    if bid in id_to_row
]

options = list(dict.fromkeys(current_labels + filtered_df["option_label"].tolist()))

chosen_labels = st.multiselect(
    "Select 3 to 5 beers",
    options=options,
    default=current_labels,
)

selected_ids = list(
    dict.fromkeys(label_to_id[lbl] for lbl in chosen_labels if lbl in label_to_id)
)
st.session_state.selected_ids = selected_ids
st.session_state.ratings = {
    bid: val for bid, val in st.session_state.ratings.items() if bid in selected_ids
}

# Add a rating control for each selected beer.
for bid in selected_ids:
    row = id_to_row[bid]
    st.session_state.ratings[bid] = st.slider(
        f"Rate {row['beer/name']} (1–5)",
        min_value=1,
        max_value=5,
        value=int(st.session_state.ratings.get(bid, 3)),
        step=1,
        key=f"rating_{bid}",
    )

# Add a "Get Recommendations" button.
get_recs_clicked = st.button("Get Recommendations")


# 4.4 INPUT VALIDATION AND MODEL CONNECTION-----------------------------------------------------------------------
recs_df = None
validation_errors = []
valid_ids = []
valid_ratings = []

if get_recs_clicked:
    # Check for duplicate selections.
    if len(selected_ids) != len(set(selected_ids)):
        validation_errors.append("You picked the same beer more than once. Remove duplicates.")

    # Require three to five different beers.
    unique_count = len(set(selected_ids))
    if unique_count < 3 or unique_count > 5:
        validation_errors.append(
            f"Please select between 3 and 5 different beers (currently {unique_count})."
        )

    # Check for missing ratings and duplicate selections.
    missing = [
        bid for bid in selected_ids
        if bid not in st.session_state.ratings or st.session_state.ratings[bid] is None
    ]
    if missing:
        validation_errors.append("Make sure every selected beer has a rating from 1 to 5.")

    # Show helpful messages when something needs fixing.
    if validation_errors:
        st.session_state.recs_status = "error"
        for msg in validation_errors:
            st.warning(msg)
    else:
        # Pass valid beer IDs and ratings to the recommendation function.
        valid_ids = selected_ids
        valid_ratings = [int(st.session_state.ratings[bid]) for bid in selected_ids]


# 4.5 RESULTS AND RESET CONTROLS-----------------------------------------------------------------------------------------
# Show a loading message while recommendations are generated.
if get_recs_clicked and not validation_errors:
    with st.spinner("Generating recommendations..."):
        # Handle missing model files or recommendation errors clearly.
        try:
            generated = get_recommendations(
                beer_ids=valid_ids,
                ratings=valid_ratings,
                model=model,
                beer_encoder=beer_encoder,
                beer_catalog=catalog_df,
                top_n=5,
            )

            # Exclude beers the user already selected.
            picked_set = {str(x) for x in valid_ids}
            if "beer/beerId" in generated.columns:
                generated = generated[~generated["beer/beerId"].astype(str).isin(picked_set)]

            st.session_state.recs_df = generated.head(5)
            st.session_state.recs_status = "success"
        except FileNotFoundError as err:
            st.session_state.recs_df = None
            st.session_state.recs_status = "error"
            st.error("Model or catalog file is missing. Run BeerModel.ipynb first.")
            st.caption(str(err))
        except Exception as err:
            st.session_state.recs_df = None
            st.session_state.recs_status = "error"
            st.error("Couldn't generate recommendations right now. Try adjusting your ratings.")
            st.caption(str(err))

# Display up to five recommendations.
if st.session_state.recs_df is not None:
    st.subheader("Top Recommendations")
    display_recs = st.session_state.recs_df.head(5)
    if display_recs.empty:
        st.info("No recommendations available for this selection.")
    else:
        for rank, (_, row) in enumerate(display_recs.iterrows(), start=1):
            # Include each beer's name, style, and ABV when available.
            name = row.get("beer/name", "Unknown beer")
            style = row.get("beer/style")
            abv = row.get("beer/ABV")

            details = []
            if pd.notna(style) and str(style).strip():
                details.append(str(style).strip())
            if pd.notna(abv):
                try:
                    details.append(f"{float(abv):.1f}% ABV")
                except (TypeError, ValueError):
                    details.append(f"{abv} ABV")

            extra = f" — {' · '.join(details)}" if details else ""
            st.markdown(f"**{rank}. {name}**{extra}")

# Let users change their ratings or reset their selections.
def reset_selections():
    st.session_state.selected_ids = []
    st.session_state.ratings = {}
    st.session_state.recs_df = None
    st.session_state.recs_status = None


st.button("Reset Selections", on_click=reset_selections)


# 4.6 HCI PRINCIPLES-------------------------------------------------------------------------------------------------------
# Visibility: Make instructions and buttons easy to find.
st.markdown("### How It Works")
st.info("Search or pick 3–5 beers, set each rating from 1 to 5, then click Get Recommendations.")

# Feedback: Show loading, success, and error messages.
if st.session_state.get("recs_status") == "success":
    st.success("Recommendations ready.")
elif st.session_state.get("recs_status") == "error":
    st.error("Couldn't generate recommendations. Check your inputs or try again.")

# Error prevention: Check inputs before generating results.
has_valid_count = 3 <= len(set(selected_ids)) <= 5
has_no_dupes = len(selected_ids) == len(set(selected_ids))
has_all_ratings = all(
    bid in st.session_state.ratings and st.session_state.ratings[bid] is not None
    for bid in selected_ids
)
ready_to_recommend = has_valid_count and has_no_dupes and has_all_ratings

# User control: Allow changes, retries, and resets.
col_retry, col_reset = st.columns(2)
with col_retry:
    st.button("Update Recommendations")
with col_reset:
    st.button("Reset Selections", key="reset_hci", on_click=reset_selections)

# Transparency: Explain recommendations and their limitations.
st.caption(
    "Suggestions are estimated from your ratings and catalog similarity patterns. "
    "They are predictions rather than guarantees, and exclude beers you have already picked."
)

# Accessibility: Use clear labels and readable text.
st.markdown(
    "Use the search box above to filter by name or style, and use the sliders to adjust ratings from 1 to 5."
)

# 4.7 USABILITY TESTING---------------------------------------------------------------------------------------------------------------
# Have at least three participants try the app, where feasible.
# Record feedback and improvements in the report.
# Keep participant notes out of the public-facing interface.
