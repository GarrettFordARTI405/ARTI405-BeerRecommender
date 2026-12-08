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
# Colorful styling for the header, step cards, and recommendation cards.----------------------------------------------------------------
st.markdown(
    """
<style>
.block-container {padding-top: 2rem; max-width: 820px;}
.hero {
  background: linear-gradient(120deg, #F59E0B 0%, #E07A10 45%, #B4461E 100%);
  border-radius: 20px; padding: 28px 30px 24px; color: #fff;
  box-shadow: 0 10px 28px rgba(180, 70, 30, 0.25); margin-bottom: 1.2rem;
}
.hero h1 {color: #fff; font-size: 2.6rem; margin: 0; padding: 0; line-height: 1.1;}
.hero p {color: #FFF4E0; font-size: 1.08rem; margin: 8px 0 14px;}
.hero-steps {display: flex; flex-wrap: wrap; gap: 8px;}
.hero-step {
  background: rgba(255, 255, 255, 0.2); border: 1px solid rgba(255, 255, 255, 0.35);
  border-radius: 999px; padding: 4px 12px; font-size: 0.9rem; color: #fff;
}
.step-title {display: flex; align-items: center; gap: 10px; margin: 2px 0 6px;}
.step-num {
  background: #E07A10; color: #fff; width: 30px; height: 30px; border-radius: 50%;
  display: inline-flex; align-items: center; justify-content: center; font-weight: 700;
}
.step-title span.txt {font-size: 1.25rem; font-weight: 700; color: #3A2414;}
.step-sub {color: #7A5638; font-size: 0.95rem; margin: 0 0 8px 40px;}
.pill {
  display: inline-block; border-radius: 999px; padding: 3px 12px; font-size: 0.85rem;
  font-weight: 600; margin-top: 4px;
}
.pill-wait {background: #FDE7C3; color: #8A4B0B;}
.pill-ok {background: #D9F2DD; color: #1E6B33;}
.beer-name {font-weight: 600; color: #3A2414; line-height: 1.25;}
.chip {
  display: inline-block; border-radius: 999px; padding: 2px 10px; font-size: 0.78rem;
  font-weight: 600; margin: 4px 6px 0 0;
}
.rec-card {
  background: #FFFFFF; border-radius: 16px; padding: 16px 18px; margin-bottom: 14px;
  border-left: 7px solid var(--accent); box-shadow: 0 3px 14px rgba(58, 36, 20, 0.08);
  display: flex; gap: 16px; align-items: flex-start;
}
.rank {
  background: var(--accent); color: #fff; min-width: 42px; height: 42px; border-radius: 50%;
  display: flex; align-items: center; justify-content: center; font-weight: 800; font-size: 1.15rem;
}
.rec-body {flex: 1;}
.rec-top {display: flex; justify-content: space-between; align-items: baseline; gap: 10px; flex-wrap: wrap;}
.rec-name {font-size: 1.15rem; font-weight: 700; color: #3A2414;}
.match {font-weight: 700; font-size: 0.9rem; color: var(--accent);}
.stars {position: relative; display: inline-block; font-size: 1.15rem; letter-spacing: 2px; color: #E9DCC8;}
.stars-fill {position: absolute; top: 0; left: 0; overflow: hidden; white-space: nowrap; color: #F5A400;}
.score {color: #7A5638; font-size: 0.9rem; margin-left: 6px;}
.why {color: #5C4330; font-size: 0.92rem; margin-top: 6px;}
.empty-state {
  background: #FFFFFF; border: 2px dashed #F2C98F; border-radius: 16px; padding: 22px;
  text-align: center; color: #7A5638;
}
</style>
""",
    unsafe_allow_html=True,
)

# Display the DiscoverBeer title and a short description, and explain how to select
# three to five beers and rate them 1–5.---------------------------------------------------------------------------------------------------
st.markdown(
    '<div class="hero"><h1>🍺 DiscoverBeer</h1>'
    "<p>Tell us about a few beers you've tried, and we'll suggest new ones you're likely to enjoy.</p>"
    '<div class="hero-steps">'
    '<span class="hero-step">1 · Pick 3–5 beers</span>'
    '<span class="hero-step">2 · Rate each from 1 to 5</span>'
    '<span class="hero-step">3 · Get recommendations</span>'
    "</div></div>",
    unsafe_allow_html=True,
)

# Explain that recommendations are estimates, not guarantees.------------------------------------------------------------------------------
with st.sidebar:
    st.markdown("## 🍻 How it works")
    st.markdown(
        "1. **Narrow the list** by beer type (optional).\n"
        "2. **Pick 3 to 5 beers** you've had before.\n"
        "3. **Rate each one** from 1 (didn't like it) to 5 (loved it).\n"
        "4. Click **Get Recommendations**."
    )
    st.markdown("### What the results mean")
    st.markdown(
        "- **Stars** show the rating we estimate you'd give the beer.\n"
        "- **Match** turns that estimate into plain words.\n"
        "- **Why** names the beer you rated highly that it most resembles."
    )
    st.caption(
        "The recommendations are estimates based on your ratings and past reviews, "
        "no guarantees that you'll like every beer."
    )

if artifact_load_error:
    st.error("Unable to load model or catalog files. Run BeerModel.ipynb first.")
    st.caption(artifact_load_error)
    st.stop()


def step_header(num: int, title: str, subtitle: str) -> None:
    st.markdown(
        f'<div class="step-title"><span class="step-num">{num}</span><span class="txt">{title}</span></div>'
        f'<div class="step-sub">{subtitle}</div>',
        unsafe_allow_html=True,
    )


# Colors for beer type chips, grouped into broad families.---------------------------------------------------------------------------
STYLE_COLORS = [
    (("stout", "porter", "schwarz", "black", "brown", "dunkel", "bock"), "#6B3E26", "#F1E1D6"),
    (("ipa", "pale ale", "bitter"), "#B86E00", "#FFEFC9"),
    (("lager", "pils", "helles", "kölsch", "kolsch", "dortmunder", "märzen", "oktoberfest"), "#8A7A00", "#FBF5C8"),
    (("lambic", "sour", "gueuze", "fruit", "berliner", "flemish", "framboise", "kriek"), "#B0305C", "#FBDCE7"),
    (("wheat", "weizen", "wit", "hefe"), "#A0661A", "#FCEBD2"),
    (("belgian", "abbey", "dubbel", "tripel", "quad", "saison", "abt"), "#6B3FA0", "#EBE0F7"),
    (("barley wine", "strong", "imperial", "old ale", "scotch"), "#9C2B1F", "#F8DDD9"),
]
DEFAULT_STYLE_COLOR = ("#1F7A72", "#D6F1EE")


def style_colors(style: str):
    s = str(style).lower()
    for words, fg, bg in STYLE_COLORS:
        if any(w in s for w in words):
            return fg, bg
    return DEFAULT_STYLE_COLOR


def style_chip(style) -> str:
    if style is None or (isinstance(style, float) and pd.isna(style)) or not str(style).strip():
        return ""
    fg, bg = style_colors(style)
    return f'<span class="chip" style="color:{fg};background:{bg}">{html.escape(str(style))}</span>'


def abv_chip(abv) -> str:
    try:
        val = float(abv)
    except (TypeError, ValueError):
        return ""
    if pd.isna(val):
        return ""
    if val < 4.5:
        strength = "Light"
    elif val < 6.5:
        strength = "Medium"
    elif val < 9:
        strength = "Strong"
    else:
        strength = "Very strong"
    return f'<span class="chip" style="color:#5C4330;background:#F3E6D3">{val:.1f}% ABV · {strength}</span>'


RATING_WORDS = {1: "Didn't like it", 2: "Not for me", 3: "It was OK", 4: "Liked it", 5: "Loved it"}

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
if "recs_inputs" not in st.session_state:
    st.session_state.recs_inputs = {}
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

with st.container(border=True):
    step_header(1, "Pick beers you've tried", "Choose 3 to 5 beers. Filter by type first if the list is too long.")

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
        f"Select 3 to 5 beers ({len(filtered_df):,} available)",
        options=options,
        key="beer_select",
        on_change=sync_selected_beers,
        max_selections=5,
        placeholder="Start typing a beer name…",
    )

    selected_ids = [bid for bid in st.session_state.selected_ids if bid in id_to_label]
    st.session_state.selected_ids = selected_ids
    st.session_state.ratings = {
        bid: st.session_state.ratings.get(bid, 3) for bid in selected_ids
    }

    n_picked = len(selected_ids)
    if n_picked < 3:
        st.markdown(
            f'<span class="pill pill-wait">{n_picked} of 3–5 picked · {3 - n_picked} more to go</span>',
            unsafe_allow_html=True,
        )
    else:
        st.markdown(
            f'<span class="pill pill-ok">✓ {n_picked} beers picked — ready to rate</span>',
            unsafe_allow_html=True,
        )

# Add a rating control for each selected beer.----------------------------------------------------------------------
with st.container(border=True):
    step_header(2, "Rate them", "How much did you enjoy each one? 1 = didn't like it, 5 = loved it.")
    if not selected_ids:
        st.markdown(
            '<div class="empty-state">Your picked beers will show up here for rating.</div>',
            unsafe_allow_html=True,
        )
    for bid in selected_ids:
        row = id_to_row[bid]
        rating_key = f"rating_{bid}"
        if st.session_state.get(rating_key) not in (1, 2, 3, 4, 5):
            st.session_state[rating_key] = int(st.session_state.ratings.get(bid, 3))
        col_name, col_rating = st.columns([3, 2], vertical_alignment="center")
        with col_name:
            st.markdown(
                f'<div class="beer-name">{html.escape(str(row["beer/name"]))}</div>'
                f'{style_chip(row["beer/style"])}{abv_chip(row["beer/ABV"])}',
                unsafe_allow_html=True,
            )
        with col_rating:
            st.session_state.ratings[bid] = st.selectbox(
                f"Rate {row['beer/name']} (1–5)",
                options=[1, 2, 3, 4, 5],
                key=rating_key,
                format_func=lambda v: f"{'★' * v}{'☆' * (5 - v)}  {v} · {RATING_WORDS[v]}",
                label_visibility="collapsed",
            )


# Let users change their ratings or reset their selections.----------------------------------------------------------------
def reset_selections():
    for bid in st.session_state.get("selected_ids", []):
        st.session_state.pop(f"rating_{bid}", None)
    st.session_state.selected_ids = []
    st.session_state.ratings = {}
    st.session_state.recs_df = None
    st.session_state.recs_status = None
    st.session_state.recs_inputs = {}
    st.session_state.validation_messages = []
    st.session_state["beer_select"] = []
    st.session_state["style_filter"] = []


# Add a "Get Recommendations" button.-------------------------------------------------------------------------------
col_get, col_reset = st.columns([3, 2])
with col_get:
    get_recs_clicked = st.button(
        "Get Recommendations", type="primary", icon="🍺", use_container_width=True
    )
with col_reset:
    st.button(
        "Reset Selections", key="reset_main", on_click=reset_selections, use_container_width=True
    )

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
    st.warning(msg, icon="⚠️")

# 4.5 RESULTS AND RESET CONTROLS==========================================================================================================
def generate_and_store_recommendations(ids_to_score, ratings_to_score):
    # Show a loading message while recommendations are generated.------------------------------------------------------------------------
    with st.spinner("Pouring your recommendations..."):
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
            st.session_state.recs_inputs = dict(zip(ids_to_score, ratings_to_score))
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


def match_label(pred: float):
    """Turn a predicted 1–5 rating into plain words and a color."""
    if pred >= 4.3:
        return "Excellent match", "#1E8A4C"
    if pred >= 4.0:
        return "Great match", "#2E7FBF"
    if pred >= 3.5:
        return "Good match", "#E07A10"
    return "Worth a try", "#9C6B3E"


def closest_liked_beer(rec_id: str, rated: dict):
    """Find which beer the user rated highly that this recommendation most resembles.

    Uses cosine similarity between the model's beer taste vectors.
    """
    rec_row = id_to_row.get(rec_id)
    if rec_row is None or not rated:
        return None
    best_rating = max(rated.values())
    if best_rating < 4:
        return None
    liked = [bid for bid, r in rated.items() if r >= 4 and bid in id_to_row]
    factors = np.asarray(model["beer_factors"], dtype=np.float64)
    rec_vec = factors[int(rec_row["beer_index"])]
    best_bid, best_sim = None, -2.0
    for bid in liked:
        vec = factors[int(id_to_row[bid]["beer_index"])]
        denom = np.linalg.norm(rec_vec) * np.linalg.norm(vec)
        sim = float(rec_vec @ vec / denom) if denom else -1.0
        if sim > best_sim:
            best_bid, best_sim = bid, sim
    return best_bid


def recommendation_card(rank: int, row) -> str:
    # Include each beer's name, style, and ABV when available.----------------------------------------------------------
    name = html.escape(str(row.get("beer/name", "Unknown beer")))
    pred = row.get("predicted_rating")
    pred = float(pred) if pd.notna(pred) else None

    if pred is not None:
        label, accent = match_label(pred)
        pct = max(0.0, min(100.0, pred / 5 * 100))
        stars = (
            f'<span class="stars">★★★★★<span class="stars-fill" style="width:{pct:.0f}%">★★★★★</span></span>'
            f'<span class="score">You\'d rate it about <b>{pred:.1f} / 5</b></span>'
        )
        match = f'<span class="match">{label}</span>'
    else:
        accent, stars, match = "#9C6B3E", "", ""

    rated = st.session_state.get("recs_inputs", {})
    liked_bid = closest_liked_beer(str(row.get("beer_id_str")), rated)
    if liked_bid is not None:
        liked_name = html.escape(str(id_to_row[liked_bid]["beer/name"]))
        why = (
            f"💡 <b>Why:</b> its taste profile is closest to <b>{liked_name}</b>, "
            f"which you rated {rated[liked_bid]}/5."
        )
    else:
        why = "💡 <b>Why:</b> people whose ratings resemble yours tended to rate this one highly."

    return (
        f'<div class="rec-card" style="--accent:{accent}">'
        f'<div class="rank">{rank}</div>'
        f'<div class="rec-body">'
        f'<div class="rec-top"><span class="rec-name">{name}</span>{match}</div>'
        f'<div>{style_chip(row.get("beer/style"))}{abv_chip(row.get("beer/ABV"))}</div>'
        f'<div style="margin-top:6px">{stars}</div>'
        f'<div class="why">{why}</div>'
        f"</div></div>"
    )


# Display up to five recommendations.------------------------------------------------------------------------------------
st.write("")
step_header(3, "Your recommendations", "Beers you haven't picked, ranked by how much we think you'll like them.")

# Feedback: Show loading, success, and error messages.-------------------------------------------------------
if st.session_state.get("recs_status") == "success":
    st.success("Recommendations ready. Cheers! 🍻")
elif st.session_state.get("recs_status") == "error":
    st.error("Couldn't generate recommendations. Check your inputs or try again.")

if st.session_state.recs_df is not None:
    display_recs = st.session_state.recs_df.head(5)
    if display_recs.empty:
        st.info("No recommendations available for this selection.")
    else:
        for rank, (_, row) in enumerate(display_recs.iterrows(), start=1):
            st.markdown(recommendation_card(rank, row), unsafe_allow_html=True)
else:
    st.markdown(
        '<div class="empty-state">🍺 Pick and rate 3–5 beers, then click <b>Get Recommendations</b>. '
        "Your top 5 picks will appear here.</div>",
        unsafe_allow_html=True,
    )

# 4.6 HCI PRINCIPLES===========================================================================================
# Visibility: Instructions sit in the header banner and sidebar, and each step is a numbered card.---------------
# Feedback: The pick counter, loading spinner, and success/error messages above show what is happening.--------
# Error prevention: The beer picker stops at 5 picks, and inputs are checked before generating results.--------
# User control: Ratings can be changed and Get Recommendations clicked again; Reset Selections starts over.---

# Transparency: Explain recommendations and their limitations.
st.caption(
    "Suggestions are estimated from your ratings and catalog similarity patterns. "
    "They are predictions rather than guarantees, and exclude beers you have already picked."
)

# Accessibility: Use clear labels and readable text. Every rating dropdown has a label for screen readers,
# and colors are paired with words (match labels, strength labels) so meaning does not rely on color alone.

# 4.7 USABILITY TESTING==================================================================================================================
# Have at least three participants try the app, where feasible.--------------------------------------------------------------------------

# Record feedback and improvements in the report.-----------------------------------------------------------------------------------------

# Keep participant notes out of the public-facing interface.------------------------------------------------------------------------------
