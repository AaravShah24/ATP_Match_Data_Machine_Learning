"""
Live ATP Match Outcome Predictor

Replays every ATP match since 2021 to build up Elo ratings (overall and per
surface), recent form and head-to-head records, then trains a logistic
regression on the pre-match state of each match. The Streamlit UI lets you
pick any two active players and a surface and get a win probability.
"""

import io
import os
import urllib.request
from collections import defaultdict, deque

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

# --- Tunables ---------------------------------------------------------------

ELO_START = 1500.0
ELO_K = 32.0
FORM_WINDOW = 10            # "recent form" = win rate over the last N matches
WARMUP_MATCHES = 800        # skip the first N matches while ratings settle
MIN_MATCHES_TO_LIST = 15    # hide players we barely know anything about
UNRANKED = 1000.0           # stand-in rank for unranked players
HOLDOUT_FRACTION = 0.2      # most recent 20% of matches used to score the model

SURFACE_CODES = {"Hard": 1, "Grass": 2, "Clay": 3}
HAND_CODES = {"R": 1, "L": 0}

LOCAL_DATA_DIR = "ATP_Match_Data"
LOCAL_YEARS = [2021, 2022, 2023, 2024]
LIVE_URL = "https://raw.githubusercontent.com/JeffSackmann/tennis_atp/master/atp_matches_{year}.csv"

# Per-player stats that become p1_* / p2_* model features, and the ones we
# also feed in as a (p1 - p2) difference.
PLAYER_STATS = ["hand", "ht", "age", "rank", "rank_points", "elo", "selo", "form", "h2h"]
DIFF_STATS = ["elo", "selo", "rank", "rank_points", "form", "h2h", "age", "ht"]


# --- Page header ------------------------------------------------------------

st.set_page_config(page_title="ATP Match Predictor", page_icon="🎾", layout="centered")

st.title("🎾 Live ATP Match Outcome Predictor")
st.markdown(
    "Predicts head-to-head ATP win probabilities using **Logistic Regression** trained on "
    "**Overall Elo (`elo_diff`)**, **Surface Elo (`selo_diff`)**, **Recent Form**, "
    "**Head-to-Head (`h2h`)**, and **ATP Rankings**."
)


def fetch_live_year(year):
    """Download one season from the public tennis_atp repo, or return None."""
    url = LIVE_URL.format(year=year)
    try:
        # Explicit timeout so a slow GitHub response can't hang app startup.
        with urllib.request.urlopen(url, timeout=10) as resp:
            return pd.read_csv(io.BytesIO(resp.read()))
    except Exception:
        return None


@st.cache_resource(ttl=86400)
def build_engine():
    # 1. Load data: bundled seasons first, then whatever newer seasons exist online.
    local_files = [os.path.join(LOCAL_DATA_DIR, f"atp_matches_{y}.csv") for y in LOCAL_YEARS]
    dfs = [pd.read_csv(f) for f in local_files if os.path.exists(f)]

    first_live_year = LOCAL_YEARS[-1] + 1
    for year in range(first_live_year, pd.Timestamp.today().year + 1):
        df_live = fetch_live_year(year)
        if df_live is not None and not df_live.empty:
            dfs.append(df_live)

    if not dfs:
        raise FileNotFoundError(
            f"No match data found in '{LOCAL_DATA_DIR}/' and the live download failed."
        )

    match_data = pd.concat(dfs, ignore_index=True)
    # A season can show up both locally and online; keep one copy of each match.
    match_data = match_data.drop_duplicates(subset=["tourney_id", "match_num"])
    # Ratings only make sense if matches are replayed in the order they happened.
    match_data = match_data.sort_values(
        ["tourney_date", "tourney_id", "match_num"], kind="stable"
    ).reset_index(drop=True)

    # 2. Replay every match, recording each player's state *before* it is played.
    elo = {}
    selo = {}
    form = defaultdict(lambda: deque(maxlen=FORM_WINDOW))
    h2h = defaultdict(int)

    player_profiles = {}
    match_counts = defaultdict(int)

    records = []
    for a, b, s, w_name, l_name, w_hand, l_hand, w_ht, l_ht, w_age, l_age, w_rank, l_rank, w_pts, l_pts in zip(
        match_data["winner_id"],
        match_data["loser_id"],
        match_data["surface"],
        match_data["winner_name"],
        match_data["loser_name"],
        match_data["winner_hand"],
        match_data["loser_hand"],
        match_data["winner_ht"],
        match_data["loser_ht"],
        match_data["winner_age"],
        match_data["loser_age"],
        match_data["winner_rank"],
        match_data["loser_rank"],
        match_data["winner_rank_points"],
        match_data["loser_rank_points"],
    ):
        # Pre-match snapshot (a = winner, b = loser).
        w = elo.get(a, ELO_START)
        l = elo.get(b, ELO_START)
        sw = selo.get((a, s), ELO_START)
        sl = selo.get((b, s), ELO_START)
        f_a = sum(form[a]) / (len(form[a]) or 1)
        f_b = sum(form[b]) / (len(form[b]) or 1)
        h_ab = h2h[(a, b)]
        h_ba = h2h[(b, a)]

        records.append((w, l, sw, sl, f_a, f_b, h_ab, h_ba))

        # Overall Elo update.
        p = 1.0 / (1.0 + 10.0 ** ((l - w) / 400.0))
        elo[a] = w + ELO_K * (1.0 - p)
        elo[b] = l - ELO_K * (1.0 - p)

        # Surface-specific Elo update.
        sp = 1.0 / (1.0 + 10.0 ** ((sl - sw) / 400.0))
        selo[(a, s)] = sw + ELO_K * (1.0 - sp)
        selo[(b, s)] = sl - ELO_K * (1.0 - sp)

        form[a].append(1)
        form[b].append(0)
        h2h[(a, b)] += 1

        match_counts[a] += 1
        match_counts[b] += 1

        # Keep the most recent known profile for each player, falling back to
        # older values when this match has gaps.
        if pd.notna(w_name):
            prev_w = player_profiles.get(a, {})
            player_profiles[a] = {
                "name": w_name,
                "hand": HAND_CODES.get(w_hand, prev_w.get("hand", 1)),
                "ht": w_ht if pd.notna(w_ht) else prev_w.get("ht", np.nan),
                "age": w_age if pd.notna(w_age) else prev_w.get("age", np.nan),
                "rank": w_rank if pd.notna(w_rank) else prev_w.get("rank", UNRANKED),
                "rank_points": w_pts if pd.notna(w_pts) else prev_w.get("rank_points", 0.0),
            }
        if pd.notna(l_name):
            prev_l = player_profiles.get(b, {})
            player_profiles[b] = {
                "name": l_name,
                "hand": HAND_CODES.get(l_hand, prev_l.get("hand", 1)),
                "ht": l_ht if pd.notna(l_ht) else prev_l.get("ht", np.nan),
                "age": l_age if pd.notna(l_age) else prev_l.get("age", np.nan),
                "rank": l_rank if pd.notna(l_rank) else prev_l.get("rank", UNRANKED),
                "rank_points": l_pts if pd.notna(l_pts) else prev_l.get("rank_points", 0.0),
            }

    match_data[["p1_elo", "p2_elo", "p1_selo", "p2_selo", "p1_form", "p2_form", "p1_h2h", "p2_h2h"]] = (
        np.array(records, dtype=float)
    )

    # 3. Build the training table. p1 = winner for now; we shuffle sides below.
    df_clean = match_data.rename(columns={
        "winner_hand": "p1_hand", "winner_ht": "p1_ht", "winner_age": "p1_age",
        "winner_rank": "p1_rank", "winner_rank_points": "p1_rank_points",
        "loser_hand": "p2_hand", "loser_ht": "p2_ht", "loser_age": "p2_age",
        "loser_rank": "p2_rank", "loser_rank_points": "p2_rank_points",
    })
    p1_cols = [f"p1_{c}" for c in PLAYER_STATS]
    p2_cols = [f"p2_{c}" for c in PLAYER_STATS]
    # Explicit allow-list instead of a drop-list: any unexpected column in a
    # newly downloaded season can't sneak into the features.
    df_clean = df_clean[["surface"] + p1_cols + p2_cols].copy()

    # Encode categoricals *before* swapping so every column is numeric.
    df_clean["surface"] = df_clean["surface"].map(SURFACE_CODES)
    df_clean["p1_hand"] = df_clean["p1_hand"].map(HAND_CODES)
    df_clean["p2_hand"] = df_clean["p2_hand"].map(HAND_CODES)
    df_clean = df_clean.apply(pd.to_numeric, errors="coerce")

    # Randomly flip half the rows so the model can't learn "p1 always wins".
    swap = np.random.default_rng(42).random(len(df_clean)) < 0.5
    df_clean["target"] = np.where(swap, 0, 1)
    df_clean.loc[swap, p1_cols + p2_cols] = df_clean.loc[swap, p2_cols + p1_cols].to_numpy()

    df_clean = df_clean.iloc[WARMUP_MATCHES:].reset_index(drop=True)
    df_clean[["p1_rank", "p2_rank"]] = df_clean[["p1_rank", "p2_rank"]].fillna(UNRANKED)
    medians = df_clean.median(numeric_only=True)
    df_clean = df_clean.fillna(medians)

    for c in DIFF_STATS:
        df_clean[f"{c}_diff"] = df_clean[f"p1_{c}"] - df_clean[f"p2_{c}"]

    df_clean = df_clean.drop_duplicates().reset_index(drop=True)

    X = df_clean.drop(columns=["target"])
    y = df_clean["target"]
    feature_columns = X.columns.tolist()

    # 4. Honest accuracy check: train on older matches, score on the newest ones.
    split = int(len(X) * (1 - HOLDOUT_FRACTION))
    eval_scaler = StandardScaler().fit(X.iloc[:split])
    eval_model = LogisticRegression(max_iter=1000, random_state=42)
    eval_model.fit(eval_scaler.transform(X.iloc[:split]), y.iloc[:split])
    holdout_accuracy = eval_model.score(eval_scaler.transform(X.iloc[split:]), y.iloc[split:])

    # Final model uses everything.
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    model = LogisticRegression(max_iter=1000, random_state=42)
    model.fit(X_scaled, y)

    # 5. Current snapshot of every player with enough history to be listed.
    active_players = {}
    for pid, prof in player_profiles.items():
        if match_counts[pid] < MIN_MATCHES_TO_LIST:
            continue
        name = prof["name"]
        # Two IDs can share a name; keep whichever has played more.
        if name in active_players and match_counts[pid] <= active_players[name]["matches"]:
            continue
        active_players[name] = {
            "id": pid,
            "matches": match_counts[pid],
            "hand": prof["hand"] if pd.notna(prof["hand"]) else 1,
            "ht": prof["ht"] if pd.notna(prof["ht"]) else float(medians["p1_ht"]),
            "age": prof["age"] if pd.notna(prof["age"]) else float(medians["p1_age"]),
            "rank": prof["rank"] if pd.notna(prof["rank"]) else UNRANKED,
            "rank_points": prof["rank_points"] if pd.notna(prof["rank_points"]) else 0.0,
            "elo": elo.get(pid, ELO_START),
            "Hard": selo.get((pid, "Hard"), ELO_START),
            "Grass": selo.get((pid, "Grass"), ELO_START),
            "Clay": selo.get((pid, "Clay"), ELO_START),
            "form": sum(form[pid]) / (len(form[pid]) or 1),
        }

    latest_date = str(int(match_data["tourney_date"].max()))
    formatted_date = f"{latest_date[:4]}-{latest_date[4:6]}-{latest_date[6:]}"

    return (
        model, scaler, feature_columns, active_players, dict(h2h),
        len(match_data), formatted_date, holdout_accuracy,
    )


def build_feature_row(pa, pb, surface_name, h_ab, h_ba):
    """Model input for 'pa vs pb' on the given surface, using the same columns as training."""
    row = {"surface": SURFACE_CODES[surface_name]}
    for prefix, player, h in (("p1", pa, h_ab), ("p2", pb, h_ba)):
        row[f"{prefix}_hand"] = player["hand"]
        row[f"{prefix}_ht"] = player["ht"]
        row[f"{prefix}_age"] = player["age"]
        row[f"{prefix}_rank"] = player["rank"]
        row[f"{prefix}_rank_points"] = player["rank_points"]
        row[f"{prefix}_elo"] = player["elo"]
        row[f"{prefix}_selo"] = player[surface_name]
        row[f"{prefix}_form"] = player["form"]
        row[f"{prefix}_h2h"] = h
    for c in DIFF_STATS:
        row[f"{c}_diff"] = row[f"p1_{c}"] - row[f"p2_{c}"]
    return row


# --- Train (cached for a day) -----------------------------------------------

with st.spinner("Loading ATP match history, computing live Elo ratings, and training Logistic Regression..."):
    try:
        model, scaler, feature_columns, active_players, h2h, total_matches, last_updated, holdout_accuracy = build_engine()
    except FileNotFoundError as err:
        st.error(str(err))
        st.stop()

st.caption(
    f"Synced with **{total_matches:,} ATP matches** through **{last_updated}**. "
    f"Accuracy on the most recent {HOLDOUT_FRACTION:.0%} of matches: **{holdout_accuracy:.1%}**."
)
st.divider()

# --- Player / surface pickers -----------------------------------------------

player_names = sorted(active_players.keys())
if len(player_names) < 2:
    st.error("Not enough players with match history to make a prediction.")
    st.stop()

default_p1 = player_names.index("Carlos Alcaraz") if "Carlos Alcaraz" in player_names else 0
default_p2 = player_names.index("Jannik Sinner") if "Jannik Sinner" in player_names else 1
if default_p2 == default_p1:
    default_p2 = 1 if default_p1 == 0 else 0

col1, col2 = st.columns(2)
with col1:
    p1_name = st.selectbox("Player 1", player_names, index=default_p1)
with col2:
    p2_name = st.selectbox("Player 2", player_names, index=default_p2)

surface_name = st.radio("Court Surface", list(SURFACE_CODES), horizontal=True)
surface_map = SURFACE_CODES

# --- Prediction -------------------------------------------------------------

if p1_name == p2_name:
    st.warning("Select two different players to predict a match outcome.")
else:
    p1 = active_players[p1_name]
    p2 = active_players[p2_name]

    # .get() so looking up a pair that never met doesn't add keys to the cached dict.
    p1_h2h = h2h.get((p1["id"], p2["id"]), 0)
    p2_h2h = h2h.get((p2["id"], p1["id"]), 0)

    row = build_feature_row(p1, p2, surface_name, p1_h2h, p2_h2h)
    reverse_row = build_feature_row(p2, p1, surface_name, p2_h2h, p1_h2h)

    # Score the match from both sides and average, so swapping the two
    # dropdowns always gives mirror-image probabilities.
    input_df = pd.DataFrame([row, reverse_row])[feature_columns]
    input_scaled = scaler.transform(input_df)
    forward, backward = model.predict_proba(input_scaled)[:, 1]

    prob_p1 = float((forward + (1.0 - backward)) / 2.0)
    prob_p2 = 1.0 - prob_p1

    st.subheader(f"Predicted Win Probability ({surface_name} Court)")
    st.progress(prob_p1)

    res1, res2 = st.columns(2)
    with res1:
        st.metric(
            label=f"{'🏆' if prob_p1 >= prob_p2 else '🎾'} {p1_name}",
            value=f"{prob_p1:.1%}",
            delta=f"{row['selo_diff']:+.1f} {surface_name} Elo diff",
        )
        st.caption(
            f"ATP Rank: **#{int(p1['rank'])}** | Overall Elo: **{p1['elo']:.0f}** | "
            f"{surface_name} Elo: **{p1[surface_name]:.0f}** | Last {FORM_WINDOW} Form: **{p1['form']:.0%}**"
        )

    with res2:
        st.metric(
            label=f"{'🏆' if prob_p2 > prob_p1 else '🎾'} {p2_name}",
            value=f"{prob_p2:.1%}",
            delta=f"{-row['selo_diff']:+.1f} {surface_name} Elo diff",
        )
        st.caption(
            f"ATP Rank: **#{int(p2['rank'])}** | Overall Elo: **{p2['elo']:.0f}** | "
            f"{surface_name} Elo: **{p2[surface_name]:.0f}** | Last {FORM_WINDOW} Form: **{p2['form']:.0%}**"
        )

    with st.expander("View Head-to-Head & Model Feature Breakdown"):
        st.write(f"**Head-to-Head Record (since {LOCAL_YEARS[0]}):** {p1_name} **{p1_h2h} – {p2_h2h}** {p2_name}")
        st.dataframe(
            pd.DataFrame({
                "Feature": [
                    "Overall Elo Diff",
                    f"{surface_name} Elo Diff",
                    "ATP Rank Diff",
                    f"Recent Form Diff (Last {FORM_WINDOW})",
                    "H2H Diff",
                ],
                "Value (P1 - P2)": [
                    f"{row['elo_diff']:+.1f}",
                    f"{row['selo_diff']:+.1f}",
                    f"{row['rank_diff']:+.0f}",
                    f"{row['form_diff']:+.2f}",
                    f"{int(row['h2h_diff']):+d}",
                ],
            }),
            hide_index=True,
            use_container_width=True,
        )
