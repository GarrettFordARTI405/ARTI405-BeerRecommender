# ============================================================
# PART 4 — STREAMLIT INTERFACE AND USER EXPERIENCE
# Assigned to: Ryan Conlon
# ============================================================


# 4.1 IMPORT LIBRARIES AND LOAD SAVED FILES============================================================================
# Import Streamlit and the recommendation function.--------------------------------------------------------------------
import html
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import streamlit as st

st.set_page_config(page_title="DiscoverBeer", layout="centered")

def normalize_id_str(series: pd.Series) -> pd.Series:
    """Convert numeric/float IDs like '100.0' or 100.0 to clean integer strings like '100'."""
    numeric = pd.to_numeric(series, errors="coerce")
    out = pd.Series(index=series.index, dtype="object")
    valid_num = numeric.notna()
    out.loc[valid_num] = numeric.loc[valid_num].astype(np.int64).astype(str)
    out.loc[~valid_num] = series.loc[~valid_num].astype(str).str.strip()
    return out

def estimate_user_factors(beer_ids, ratings, model, beer_encoder) -> np.ndarray:
    """Estimate a new user's latent taste vector from their rated beers."""
    ids = np.asarray(normalize_id_str(pd.Series(list(beer_ids))), dtype=str)
    idx = beer_encoder.transform(ids)
    scores = np.asarray(ratings, dtype=np.float64)

    beer_bias = np.asarray(model["beer_bias"], dtype=np.float64)
    beer_factors = np.asarray(model["beer_factors"], dtype=np.float64)
    global_mean = float(model["global_mean"])
    reg_val = float(model["regularization"])

    residuals = scores - global_mean - beer_bias[idx]
    factors = beer_factors[idx]
    reg_eye = reg_val * np.eye(factors.shape[1], dtype=np.float64)
    return np.linalg.solve(factors.T @ factors + reg_eye, factors.T @ residuals)

def recommend_beers(
    beer_ids,
    ratings,
    model,
    beer_encoder,
    beer_catalog,
    top_n: int = 5,
) -> pd.DataFrame:
    """Predict ratings on a 1-5 scale, exclude already-selected beers, and return top_n."""
    user_vec = estimate_user_factors(beer_ids, ratings, model, beer_encoder)

    global_mean = float(model["global_mean"])
    beer_bias = np.asarray(model["beer_bias"], dtype=np.float64)
    beer_factors = np.asarray(model["beer_factors"], dtype=np.float64)

    preds = np.clip(global_mean + beer_bias + beer_factors @ user_vec, 1.0, 5.0)

    out = beer_catalog[["beer_id_str", "beer/name", "beer/style", "beer/ABV", "beer_index"]].copy()
    valid_mask = (out["beer_index"] >= 0) & (out["beer_index"] < len(preds))
    out = out.loc[valid_mask].copy()
    out["predicted_rating"] = preds[out["beer_index"].to_numpy()]

    picked = set(normalize_id_str(pd.Series(list(beer_ids))))
    out = out[~out["beer_id_str"].isin(picked)]
    out = out.sort_values("predicted_rating", ascending=False).head(top_n)
    return out[["beer_id_str", "beer/name", "beer/style", "beer/ABV", "predicted_rating"]]

# Load the saved model and beer catalog.------------------------------------------------------------------------------
MODEL_PATH = Path("beer_model.joblib")
ENCODER_PATH = Path("beer_encoder.joblib")
CATALOG_PATH = Path("beer_catalog.csv")

@st.cache_resource
def load_artifacts(model_path: Path = MODEL_PATH, encoder_path: Path = ENCODER_PATH):
    if not model_path.exists():
        raise FileNotFoundError(f"Missing {model_path}. Run BeerModel.ipynb first.")
    if not encoder_path.exists():
        raise FileNotFoundError(f"Missing {encoder_path}. Run BeerModel.ipynb first.")

    loaded_model = joblib.load(model_path)
    loaded_encoder = joblib.load(encoder_path)

    required_keys = {"global_mean", "beer_bias", "beer_factors", "regularization"}
    if not isinstance(loaded_model, dict) or not required_keys.issubset(loaded_model.keys()):
        missing_keys = (
            sorted(required_keys - set(loaded_model.keys()))
            if isinstance(loaded_model, dict)
            else list(required_keys)
        )
        raise ValueError(f"Model file is missing required keys: {missing_keys}")

    return loaded_model, loaded_encoder

@st.cache_data
def load_catalog(catalog_path: Path = CATALOG_PATH) -> pd.DataFrame:
    if not catalog_path.exists():
        raise FileNotFoundError(f"Missing {catalog_path}. Run BeerModel.ipynb first.")

    df = pd.read_csv(catalog_path)
    for col in ("beer/beerId", "beer/name"):
        if col not in df.columns:
            raise ValueError(f"Missing required column in catalog: {col}")

    if "beer/style" not in df.columns:
        df["beer/style"] = None
    if "beer/ABV" not in df.columns:
        df["beer/ABV"] = np.nan

    df = df.dropna(subset=["beer/beerId", "beer/name"]).copy()
    df["beer_id_str"] = normalize_id_str(df["beer/beerId"])
    df = df.drop_duplicates(subset=["beer_id_str"]).copy()

    if "beer_index" not in df.columns:
        df["beer_index"] = np.arange(len(df), dtype=int)
    else:
        df["beer_index"] = pd.to_numeric(df["beer_index"], errors="coerce")
        df = df.dropna(subset=["beer_index"]).copy()
        df["beer_index"] = df["beer_index"].astype(int)

    df["beer/ABV"] = pd.to_numeric(df["beer/ABV"], errors="coerce")
    # The raw data stores some characters as HTML entities (e.g. "&#40;IPA&#41;").
    for col in ("beer/name", "beer/style"):
        df[col] = df[col].map(lambda v: html.unescape(v) if isinstance(v, str) else v)
    return df.reset_index(drop=True)

# Keep data preparation and model training in BeerModel.ipynb.---------------------------------------------------------------
artifact_load_error = None
model = None
beer_encoder = None
usable_df = pd.DataFrame()

try:
    model, beer_encoder = load_artifacts()
    catalog_df = load_catalog()
    encoder_classes = set(beer_encoder.classes_.astype(str))
    n_model_beers = len(model["beer_bias"])
    usable_df = catalog_df[
        catalog_df["beer_id_str"].isin(encoder_classes)
        & (catalog_df["beer_index"] >= 0)
        & (catalog_df["beer_index"] < n_model_beers)
    ].copy()
    if usable_df.empty:
        artifact_load_error = "No overlapping beers found between beer_catalog.csv, beer_encoder.joblib, and beer_model.joblib."
except Exception as err:
    artifact_load_error = str(err)

# 4.2 APP TITLE AND INSTRUCTIONS======================================================================================================
# Display the DiscoverBeer title and a short description.-------------------------------------------------------------------------------
st.title("DiscoverBeer")
st.write("Browse beers from the catalog and get personalized suggestions.")

# Explain how to select three to five beers and rate them 1–5.---------------------------------------------------------------------------
st.write(
    "Pick **3 to 5 beers** from the list below and give each one a rating from **1 to 5** "
    "(1 = low, 5 = high), then click **Get Recommendations**."
)

# Explain that recommendations are estimates, not guarantees.------------------------------------------------------------------------------
st.caption(
    "The recommendations are estimates based on your ratings and past reviews, "
    "no guarantees that you'll like every beer."
)

if artifact_load_error:
    st.error("Unable to load model or catalog files. Run BeerModel.ipynb first.")
    st.caption(artifact_load_error)
    st.stop()

# 4.3 BEER SELECTION AND RATING CONTROLS==================================================================================
# Let users search for beers in the catalog.------------------------------------------------------------------------------
if "selected_ids" not in st.session_state:
    st.session_state.selected_ids = []
if "ratings" not in st.session_state:
    st.session_state.ratings = {}
if "recs_df" not in st.session_state:
    st.session_state.recs_df = None
if "recs_status" not in st.session_state:
    st.session_state.recs_status = None
if "validation_messages" not in st.session_state:
    st.session_state.validation_messages = []

usable_df["style_label"] = usable_df["beer/style"].fillna("Unknown style").astype(str)
usable_df["option_label"] = (
    usable_df["beer/name"].astype(str) + " (" + usable_df["style_label"] + ")"
)
# Two different beers can share a name and style; add the ID so every label is unique.
dup_mask = usable_df["option_label"].duplicated(keep=False)
usable_df.loc[dup_mask, "option_label"] = (
    usable_df.loc[dup_mask, "option_label"] + " #" + usable_df.loc[dup_mask, "beer_id_str"]
)
label_to_id = dict(zip(usable_df["option_label"], usable_df["beer_id_str"]))
id_to_label = dict(zip(usable_df["beer_id_str"], usable_df["option_label"]))
id_to_row = {row["beer_id_str"]: row for _, row in usable_df.iterrows()}
all_styles = sorted(usable_df["style_label"].unique().tolist())

# Let users limit the beer list to certain beer types.---------------------------------------------------------------
selected_styles = st.multiselect(
    "Filter by beer type",
    options=all_styles,
    key="style_filter",
    placeholder="All beer types",
    help="Pick one or more beer types to show only those beers. Leave empty to show all beers.",
)

filtered_df = usable_df
if selected_styles:
    filtered_df = usable_df[usable_df["style_label"].isin(selected_styles)]

# The beer picker keeps its value in st.session_state["beer_select"], and
# st.session_state.selected_ids is the source of truth. The options list is
# sorted and passed without a `default`, so the widget stays the same between
# reruns. (Before, a changing `default` and reordered options gave Streamlit a
# new widget after every pick, and the next pick was lost.)
def sync_selected_beers():
    chosen = st.session_state.get("beer_select", [])
    new_ids = list(dict.fromkeys(label_to_id[lbl] for lbl in chosen if lbl in label_to_id))
    for rid in set(st.session_state.selected_ids) - set(new_ids):
        st.session_state.pop(f"rating_{rid}", None)
    st.session_state.selected_ids = new_ids

current_labels = [
    id_to_label[bid] for bid in st.session_state.selected_ids if bid in id_to_label
]
# Keep already-picked beers available even if the filter hides their type.
options = sorted(set(filtered_df["option_label"].tolist()) | set(current_labels))

# Restore the picker's value if the filter changed its options or a reset cleared it.
if st.session_state.get("beer_select") != current_labels:
    st.session_state["beer_select"] = current_labels

st.multiselect(
    "Select 3 to 5 beers",
    options=options,
    key="beer_select",
    on_change=sync_selected_beers,
    max_selections=5,
    placeholder="Choose beers",
)

selected_ids = [bid for bid in st.session_state.selected_ids if bid in id_to_label]
st.session_state.selected_ids = selected_ids
st.session_state.ratings = {
    bid: st.session_state.ratings.get(bid, 3) for bid in selected_ids
}

# Add a rating control for each selected beer.----------------------------------------------------------------------
for bid in selected_ids:
    row = id_to_row[bid]
    rating_key = f"rating_{bid}"
    if st.session_state.get(rating_key) not in (1, 2, 3, 4, 5):
        st.session_state[rating_key] = int(st.session_state.ratings.get(bid, 3))
    st.session_state.ratings[bid] = st.selectbox(
        f"Rate {row['beer/name']} (1–5)",
        options=[1, 2, 3, 4, 5],
        key=rating_key,
    )

# Add a "Get Recommendations" button.-------------------------------------------------------------------------------
get_recs_clicked = st.button("Get Recommendations")

# 4.4 INPUT VALIDATION AND MODEL CONNECTION====================================================================================
def validate_inputs(ids_list, ratings_dict):
    errors = []
    # Require three to five different beers.----------------------------------------------------------------------------
    unique_count = len(set(ids_list))
    if unique_count < 3 or unique_count > 5:
        errors.append(
            f"Please select between 3 and 5 different beers (currently {unique_count})."
        )

# Check for missing ratings and duplicate selections.-------------------------------------------------------------------------------------
    if len(ids_list) != unique_count:
        errors.append("You picked the same beer more than once. Remove duplicates.")

    missing = [
        bid for bid in ids_list
        if bid not in ratings_dict or ratings_dict[bid] is None or not (1 <= int(ratings_dict[bid]) <= 5)
    ]
    if missing:
        errors.append("Make sure every selected beer has a rating from 1 to 5.")
    return errors

# Show helpful messages when something needs fixing.--------------------------------------------------------------------------------------
validation_errors = []
valid_ids = []
valid_ratings = []
should_generate = False

if get_recs_clicked:
    validation_errors = validate_inputs(selected_ids, st.session_state.ratings)
    st.session_state.validation_messages = validation_errors
    if validation_errors:
        st.session_state.recs_status = "error"
    else:
    # Pass valid beer IDs and ratings to the recommendation function.---------------------------------------------------------------------
        valid_ids = list(selected_ids)
        valid_ratings = [int(st.session_state.ratings[bid]) for bid in valid_ids]
        should_generate = True
for msg in st.session_state.validation_messages:
    st.warning(msg)    

# 4.5 RESULTS AND RESET CONTROLS==========================================================================================================
def generate_and_store_recommendations(ids_to_score, ratings_to_score):
    # Show a loading message while recommendations are generated.------------------------------------------------------------------------
    with st.spinner("Generating recommendations..."):
        try:
            generated = recommend_beers(
                beer_ids=ids_to_score,
                ratings=ratings_to_score,
                model=model,
                beer_encoder=beer_encoder,
                beer_catalog=usable_df,
                top_n=5,
            )

            # Exclude beers the user already selected.----------------------------------------------------------------------------------------
            picked_set = set(normalize_id_str(pd.Series(list(ids_to_score))))
            if "beer_id_str" in generated.columns:
                generated = generated[~generated["beer_id_str"].isin(picked_set)]

            st.session_state.recs_df = generated.head(5)
            st.session_state.recs_status = "success"
# Handle missing model files or recommendation errors clearly.-----------------------------------------------------------------------------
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
if should_generate:
    generate_and_store_recommendations(valid_ids, valid_ratings)

# Display up to five recommendations.------------------------------------------------------------------------------------
if st.session_state.recs_df is not None:
    st.subheader("Top Recommendations")
    display_recs = st.session_state.recs_df.head(5)
    if display_recs.empty:
        st.info("No recommendations available for this selection.")
    else:
        for rank, (_, row) in enumerate(display_recs.iterrows(), start=1):
            # Include each beer's name, style, and ABV when available.----------------------------------------------------------
            name = row.get("beer/name", "Unknown beer")
            style = row.get("beer/style")
            abv = row.get("beer/ABV")
            pred = row.get("predicted_rating")

            details = []
            if pd.notna(style) and str(style).strip():
                details.append(str(style).strip())
            if pd.notna(abv):
                try:
                    details.append(f"{float(abv):.1f}% ABV")
                except (TypeError, ValueError):
                    details.append(f"{abv} ABV")
            if pd.notna(pred):
                try:
                    details.append(f"Est. {float(pred):.2f}/5")
                except (TypeError, ValueError):
                    pass

            extra = f" — {' · '.join(details)}" if details else ""
            st.markdown(f"**{rank}. {name}**{extra}")
            
# Let users change their ratings or reset their selections.----------------------------------------------------------------
def reset_selections():
    for bid in st.session_state.get("selected_ids", []):
        st.session_state.pop(f"rating_{bid}", None)
    st.session_state.selected_ids = []
    st.session_state.ratings = {}
    st.session_state.recs_df = None
    st.session_state.recs_status = None
    st.session_state.validation_messages = []
    st.session_state["beer_select"] = []
    st.session_state["style_filter"] = []

st.button("Reset Selections", key="reset_main", on_click=reset_selections)

# 4.6 HCI PRINCIPLES===========================================================================================
# Visibility: Make instructions and buttons easy to find.------------------------------------------------------
st.markdown("### How It Works")
st.info("Filter by beer type (optional), pick 3–5 beers, choose a rating from 1 to 5, then click Get Recommendations.")

# Feedback: Show loading, success, and error messages.-------------------------------------------------------
if st.session_state.get("recs_status") == "success":
    st.success("Recommendations ready.")
elif st.session_state.get("recs_status") == "error":
    st.error("Couldn't generate recommendations. Check your inputs or try again.")

# Error prevention: Check inputs before generating results.-----------------------------------------------------
hci_errors = validate_inputs(selected_ids, st.session_state.ratings)
ready_to_recommend = len(hci_errors) == 0

# User control: Allow changes, retries, and resets.------------------------------------------------------------
col_retry, col_reset = st.columns(2)
with col_retry:
    if st.button("Update Recommendations"):
        st.session_state.validation_messages = hci_errors
        if hci_errors:
            st.session_state.recs_status = "error"
        else:
            retry_ids = list(selected_ids)
            retry_ratings = [int(st.session_state.ratings[bid]) for bid in retry_ids]
            generate_and_store_recommendations(retry_ids, retry_ratings)
        st.rerun()
with col_reset:
    st.button("Reset Selections", key="reset_hci", on_click=reset_selections) 
# Transparency: Explain recommendations and their limitations.
st.caption(
    "Suggestions are estimated from your ratings and catalog similarity patterns. "
    "They are predictions rather than guarantees, and exclude beers you have already picked."
)

# Accessibility: Use clear labels and readable text.---------------------------------------------------------------------------------------
st.markdown(
    "Use the beer type filter above to narrow the list, and use the dropdowns to choose a rating from 1 to 5 for each beer."
)

    

# 4.7 USABILITY TESTING==================================================================================================================
# Have at least three participants try the app, where feasible.--------------------------------------------------------------------------

# Record feedback and improvements in the report.-----------------------------------------------------------------------------------------

# Keep participant notes out of the public-facing interface.------------------------------------------------------------------------------
