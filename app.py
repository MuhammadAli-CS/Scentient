import base64
import html
import json
import urllib.parse
import os
import sys

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(ROOT, "src"))

from dupe_finder import DUPE_BRANDS, DupeFinder, is_clone_house  # noqa: E402
from paths import (BRAND_PRICES_CSV, IMPORTANCE_CSV, METRICS_JSON, ODOR_CSV,  # noqa: E402
                   PERFUMES_CSV)

# RDKit draws structures; Mordred computes the descriptors the classifier needs.
# Either can be missing on a minimal install, so each feature degrades on its own.
try:
    from rdkit import Chem
    from rdkit.Chem import Crippen, Descriptors, rdDepictor, rdMolDescriptors
    from rdkit.Chem.Draw import rdMolDraw2D
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False

try:
    from predict import predict_smiles_proba
    PREDICT_AVAILABLE = True
except Exception:
    PREDICT_AVAILABLE = False

st.set_page_config(page_title="Scentient", page_icon=":material/science:", layout="wide")

ACCENT = "#9a3d1c"
INK = "#22201c"
MUTED = "#6f695f"
RULE = "#dcd6ca"

st.html(f"""
<style>
  .block-container {{ padding-top: 2.2rem; max-width: 1180px; }}
  h1 {{ font-weight: 500 !important; letter-spacing: -0.01em; }}
  .lede {{ color: {MUTED}; font-size: 1.02rem; max-width: 46rem; margin: -0.4rem 0 1.4rem; line-height: 1.55; }}
  .pf {{ border-top: 1px solid {RULE}; padding: 14px 0 18px; }}
  .pf-head {{ display: flex; justify-content: space-between; align-items: baseline; gap: 12px; }}
  .pf-name {{ font-family: 'Newsreader', serif; font-size: 1.32rem; line-height: 1.2; }}
  .pf-name a {{ color: {INK}; text-decoration: none; }}
  .pf-name a:hover {{ color: {ACCENT}; text-decoration: underline; }}
  .pf-score {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.82rem; color: {MUTED}; white-space: nowrap; }}
  .pf-score b {{ color: {INK}; font-weight: 500; }}
  .pf-match {{ font-family: 'IBM Plex Mono', monospace; font-size: 0.95rem; color: {ACCENT}; white-space: nowrap; }}
  .pf-meta {{ color: {MUTED}; font-size: 0.86rem; margin: 2px 0 10px; }}
  .pf-notes {{ display: grid; grid-template-columns: 3.6rem 1fr; gap: 3px 10px; font-size: 0.9rem; margin: 0; }}
  .pf-notes dt {{ color: {MUTED}; font-size: 0.78rem; padding-top: 2px; }}
  .pf-notes dd {{ margin: 0; color: {INK}; }}
  .pf-notes mark {{ background: none; color: {ACCENT}; font-weight: 600; }}
  .pf-accords {{ margin-top: 10px; display: flex; flex-wrap: wrap; gap: 6px; }}
  .pf-accords span {{ font-size: 0.75rem; color: {MUTED}; border: 1px solid {RULE}; border-radius: 3px; padding: 1px 7px; }}
  .count {{ color: {MUTED}; font-size: 0.88rem; margin: 6px 0 4px; }}
  .mol {{ display: flex; justify-content: center; border: 1px solid {RULE}; border-radius: 4px; background: #fff; padding: 8px; }}
  .verdict {{ font-family: 'Newsreader', serif; font-size: 2.6rem; line-height: 1; margin: 2px 0 6px; color: {ACCENT}; }}
  .small {{ color: {MUTED}; font-size: 0.85rem; }}
  .pf-price {{ display: flex; flex-wrap: wrap; gap: 4px 14px; align-items: baseline; font-size: 0.84rem; color: {MUTED}; margin: -4px 0 10px; }}
  .pf-price b {{ color: {INK}; font-weight: 500; font-family: 'IBM Plex Mono', monospace; }}
  .pf-price a {{ color: {ACCENT}; }}
  .save {{ color: #2f6b3a; font-weight: 500; }}
</style>
""")


# ----------------------------------------------------------------- data

@st.cache_data(show_spinner=False)
def load_perfumes():
    df = pd.read_csv(PERFUMES_CSV, sep=";", low_memory=False)
    prices = pd.read_csv(BRAND_PRICES_CSV)
    df = df.merge(prices, on="Brand", how="left")
    df["Rating Value"] = pd.to_numeric(df["Rating Value"].astype(str).str.replace(",", "."), errors="coerce").fillna(0.0)
    df["Rating Count"] = pd.to_numeric(df["Rating Count"].astype(str).str.replace(",", ""), errors="coerce").fillna(0).astype(int)
    df["Year"] = pd.to_numeric(df["Year"], errors="coerce")
    return df


@st.cache_resource(show_spinner="Indexing notes and accords…")
def get_dupe_finder():
    return DupeFinder(PERFUMES_CSV)


@st.cache_resource(show_spinner="Indexing notes and accords…")
def get_search_index():
    from sklearn.feature_extraction.text import TfidfVectorizer

    df = load_perfumes()

    def notes(col):
        return df[col].fillna("").str.lower()

    accords = df[[f"mainaccord{i}" for i in range(1, 6)]].fillna("").astype(str).agg(" ".join, axis=1).str.lower()
    corpus = notes("Top") + " " + notes("Middle") + " " + notes("Base") + " " + accords + " " + accords
    vectorizer = TfidfVectorizer(token_pattern=r"(?u)\b[a-z][a-z]+\b", ngram_range=(1, 2), sublinear_tf=True, min_df=2)
    return vectorizer, vectorizer.fit_transform(corpus)


@st.cache_data(show_spinner=False, max_entries=500)
def search_names(query):
    return get_dupe_finder().search(query, limit=8)


@st.cache_data(show_spinner=False)
def dupes_for(idx):
    # Score generously, then filter in the page; one pass is ~2s.
    return get_dupe_finder().find_dupes(base_idx=idx, top_n=300)


def load_metrics():
    if os.path.exists(METRICS_JSON):
        with open(METRICS_JSON) as f:
            return json.load(f)
    return None


# ----------------------------------------------------------------- rendering helpers

def nice(slug):
    return str(slug).replace("-", " ").title()


def split_notes(value):
    if isinstance(value, list):
        return value
    if pd.isna(value):
        return []
    return [n.strip() for n in str(value).split(",") if n.strip()]


def notes_html(notes, shared=None, limit=6):
    if not notes:
        return f"<span style='color:{MUTED}'>not listed</span>"
    out = []
    for n in notes[:limit]:
        text = html.escape(n)
        out.append(f"<mark>{text}</mark>" if shared and n.lower() in shared else text)
    more = f" <span style='color:{MUTED}'>+{len(notes) - limit}</span>" if len(notes) > limit else ""
    return ", ".join(out) + more


def perfume_card(row, right_html, shared=None, compare_price=None):
    year = f" · {int(row['Year'])}" if pd.notna(row.get("Year")) else ""
    accords = [a for a in (row.get(f"mainaccord{i}") for i in range(1, 6)) if isinstance(a, str)]
    accord_html = "".join(f"<span>{html.escape(a)}</span>" for a in accords)
    return f"""
    <div class="pf">
      <div class="pf-head">
        <div class="pf-name"><a href="{html.escape(str(row['url']))}" target="_blank">{html.escape(nice(row['Perfume']))}</a></div>
        {right_html}
      </div>
      <div class="pf-meta">{html.escape(nice(row['Brand']))}{year} · {html.escape(str(row['Gender']).title())}</div>
      {price_html(row, compare_price)}
      <dl class="pf-notes">
        <dt>Top</dt><dd>{notes_html(split_notes(row['Top']), shared)}</dd>
        <dt>Heart</dt><dd>{notes_html(split_notes(row['Middle']), shared)}</dd>
        <dt>Base</dt><dd>{notes_html(split_notes(row['Base']), shared)}</dd>
      </dl>
      <div class="pf-accords">{accord_html}</div>
    </div>"""


def price_html(row, compare_to=None):
    """Brand-level price estimate plus a live shopping search for real prices."""
    query = urllib.parse.quote_plus(f"{nice(row['Brand'])} {nice(row['Perfume'])} perfume")
    link = f"<a href='https://www.google.com/search?tbm=shop&q={query}' target='_blank'>Check prices</a>"
    usd = row.get("usd_per_100ml")
    if pd.isna(usd):
        return f"<div class='pf-price'><span>Price not estimated</span>{link}</div>"
    parts = [f"<span>~<b>${usd:,.0f}</b> per 100 ml · {html.escape(str(row['tier']))}</span>"]
    if compare_to is not None and pd.notna(compare_to) and usd < compare_to:
        parts.append(f"<span class='save'>about ${compare_to - usd:,.0f} less</span>")
    parts.append(link)
    return f"<div class='pf-price'>{''.join(parts)}</div>"


def rating_html(row):
    return (f"<div class='pf-score'><b>{row['Rating Value']:.2f}</b> / 5 · "
            f"{int(row['Rating Count']):,} ratings</div>")


def render_grid(rows, right_fn, shared=None, compare_price=None):
    cols = st.columns(2, gap="large")
    for i, (_, row) in enumerate(rows.iterrows()):
        cols[i % 2].html(perfume_card(row, right_fn(row), shared, compare_price))


def bar_chart(df, x, y, x_title, height, fmt=".2f", domain=None):
    scale = alt.Scale(domain=domain) if domain else alt.Undefined
    return (
        alt.Chart(df)
        .mark_bar(color=ACCENT, height={"band": 0.7}, clip=True)
        .encode(
            x=alt.X(f"{x}:Q", title=x_title, scale=scale),
            y=alt.Y(f"{y}:N", sort="-x", title=None, axis=alt.Axis(labelOverlap=False)),
            tooltip=[alt.Tooltip(y), alt.Tooltip(x, format=fmt)],
        )
        .properties(height=height)
        .configure(background="transparent")
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=RULE, domainColor=RULE,
                        tickColor=RULE, labelFont="IBM Plex Sans", titleFont="IBM Plex Sans",
                        labelFontSize=12, titleFontWeight="normal", labelLimit=220)
        .configure_view(strokeWidth=0)
    )


def page_header(title, lede):
    st.title(title)
    st.html(f"<p class='lede'>{lede}</p>")


# ----------------------------------------------------------------- pages

PRICE_TIERS = ["Budget", "Mid-range", "Designer", "Niche", "Luxury niche"]


def page_browse():
    df = load_perfumes()
    page_header(
        "Browse the catalogue",
        f"{len(df):,} perfumes from {df['Brand'].nunique():,} houses, scraped from Fragrantica. "
        "Filter by note, house or rating. Each name links to its Fragrantica page.",
    )

    c1, c2, c3, c4 = st.columns([1.2, 1.2, 1, 1])
    note = c1.text_input("Contains note", placeholder="oud, iris, fig…")
    brand = c2.text_input("House", placeholder="Guerlain, Lattafa…")
    gender = c3.selectbox("For", ["Anyone", "Women", "Men", "Unisex"])
    sort = c4.selectbox("Sort by", ["Most rated", "Highest rated", "Newest"])

    c5, c6, c7 = st.columns([1.2, 1.2, 2])
    min_rating = c5.slider("Minimum rating", 0.0, 5.0, 3.5, 0.1)
    min_votes = c6.select_slider("Minimum number of ratings", [0, 10, 50, 100, 500, 1000, 5000], value=50)
    tiers = c7.multiselect("Price tier", PRICE_TIERS, placeholder="Any price",
                           help="Typical price per 100 ml for the house. Houses without an estimate are hidden when a tier is picked.")

    view = df[(df["Rating Value"] >= min_rating) & (df["Rating Count"] >= min_votes)]
    if gender != "Anyone":
        view = view[view["Gender"].str.lower() == gender.lower()]
    if brand:
        view = view[view["Brand"].str.replace("-", " ").str.contains(brand.strip(), case=False, na=False)]
    if tiers:
        view = view[view["tier"].isin(tiers)]
    if note:
        needle = note.strip()
        view = view[view[["Top", "Middle", "Base"]].apply(
            lambda c: c.str.contains(needle, case=False, na=False, regex=False)).any(axis=1)]

    sort_cols = {"Most rated": ["Rating Count"], "Highest rated": ["Rating Value", "Rating Count"], "Newest": ["Year", "Rating Count"]}
    view = view.sort_values(sort_cols[sort], ascending=False)

    per_page = 20
    pages = max(1, int(np.ceil(len(view) / per_page)))
    if len(view) == 0:
        st.info("Nothing matches those filters. Try a lower rating or vote threshold.")
        return
    top_l, top_r = st.columns([3, 1])
    page = top_r.number_input(f"Page (of {pages:,})", 1, pages, 1)
    top_l.html(f"<p class='count'>{len(view):,} perfumes · showing {(page - 1) * per_page + 1}–{min(page * per_page, len(view))}</p>")
    render_grid(view.iloc[(page - 1) * per_page: page * per_page], rating_html)


SEARCH_EXAMPLES = {
    "Smoky leather": "leather smoke birch tobacco",
    "Summer citrus": "bergamot lemon grapefruit neroli fresh",
    "Gourmand": "vanilla tonka caramel coffee",
    "Green and earthy": "vetiver galbanum fig leaf green",
    "Powdery iris": "iris orris violet powdery",
}


def page_search():
    df = load_perfumes()
    page_header(
        "Search by description",
        "Type the notes or accords you want. Results are ranked by TF-IDF similarity over each "
        "perfume's listed notes and main accords, so concrete words like “fig” or “incense” work "
        "better than moods like “cosy”.",
    )

    if "search_q" not in st.session_state:
        st.session_state.search_q = SEARCH_EXAMPLES["Gourmand"]

    def use_example():
        pick = st.session_state.search_pick
        if pick:
            st.session_state.search_q = SEARCH_EXAMPLES[pick]

    st.pills("Examples", list(SEARCH_EXAMPLES), key="search_pick", on_change=use_example)
    c1, c2, c3 = st.columns([3, 1, 1])
    query = c1.text_input("Notes and accords", key="search_q")
    gender = c2.selectbox("For", ["Anyone", "Women", "Men", "Unisex"])
    min_votes = c3.select_slider("Min. ratings", [0, 10, 50, 100, 500, 1000], value=50)

    if not query.strip():
        return
    from sklearn.metrics.pairwise import cosine_similarity

    vectorizer, matrix = get_search_index()
    sims = cosine_similarity(vectorizer.transform([query.lower()]), matrix).ravel()
    view = df.assign(score=sims)
    view = view[(view["score"] > 0) & (view["Rating Count"] >= min_votes)]
    if gender != "Anyone":
        view = view[view["Gender"].str.lower() == gender.lower()]
    view = view.sort_values(["score", "Rating Count"], ascending=False).head(20)

    if view.empty:
        st.info("None of those words appear in the note lists. Try specific notes such as rose, amber or cedar.")
        return
    words = {w for w in query.lower().replace(",", " ").split()}
    shared = {n.lower() for _, r in view.iterrows() for n in split_notes(r["Top"]) + split_notes(r["Middle"]) + split_notes(r["Base"])
              if any(w in n.lower().split() for w in words)}
    st.html(f"<p class='count'>Top {len(view)} matches. Notes that match your words are highlighted.</p>")
    render_grid(view, lambda r: f"<div class='pf-match'>{r['score']:.2f}</div>", shared)


DUPE_EXAMPLES = {
    "Creed Aventus": "creed aventus",
    "Baccarat Rouge 540": "maison francis kurkdjian baccarat rouge 540",
    "PdM Althaïr": "parfums de marly althair",
    "Tom Ford Lost Cherry": "tom ford lost cherry",
    "YSL Black Opium": "yves saint laurent black opium",
}


def page_alternatives():
    finder = get_dupe_finder()
    page_header(
        "Find alternatives",
        "Pick a perfume and get others with a similar note structure. Rare notes count for more than "
        "common ones, a note in the same layer scores higher than one in a different layer, "
        "and the same house's flankers are pushed down.",
    )

    if "dupe_q" not in st.session_state:
        st.session_state.dupe_q = DUPE_EXAMPLES["Baccarat Rouge 540"]

    def use_example():
        pick = st.session_state.dupe_pick
        if pick:
            st.session_state.dupe_q = DUPE_EXAMPLES[pick]

    st.pills("Examples", list(DUPE_EXAMPLES), key="dupe_pick", on_change=use_example)
    c1, c2 = st.columns([1, 1])
    query = c1.text_input("Perfume name", key="dupe_q")
    candidates = search_names(query) if query.strip() else []
    if not candidates:
        st.info("Type a perfume name, optionally with the house.")
        return
    idx = c2.selectbox("Closest catalogue entries", [i for i, _ in candidates], format_func=finder.describe)

    f1, f2, f3, f4 = st.columns([1, 1, 1.2, 1.2])
    cheaper = f1.toggle("Cheaper than the original", help="Uses the typical price per 100 ml for each house.")
    hide_same = f1.toggle("Hide the same house", value=True)
    clones_only = f2.toggle("Clone houses only", help="Houses known for dupes: " + ", ".join(d.title() for d in DUPE_BRANDS))
    max_price = f3.select_slider("Max price per 100 ml", ["Any", 30, 50, 75, 100, 150, 200, 300], value="Any")
    min_votes = f4.select_slider("Min. ratings", [0, 10, 50, 100, 500], value=10)

    base = finder.df.iloc[idx]
    perfumes = load_perfumes()
    base_full = perfumes.iloc[idx]
    # Highlight using the raw note names shown on the cards, not the matcher's normalized ones.
    base_notes = {n.lower() for c in ("Top", "Middle", "Base") for n in split_notes(base_full[c])}
    base_price = base_full.get("usd_per_100ml")
    st.html(f"<p class='count'>Your pick</p>{perfume_card(base_full, rating_html(base_full))}")

    with st.spinner("Comparing against the whole catalogue…"):
        results = dupes_for(idx)
    if results is None or results.empty:
        st.warning("No comparable perfumes found.")
        return
    results = results.merge(perfumes[["Rating Count", "usd_per_100ml"]], left_on="index", right_index=True)
    results = results[results["Rating Count"] >= min_votes]
    if clones_only:
        results = results[results["Brand"].map(is_clone_house)]
    if cheaper:
        if pd.isna(base_price):
            st.caption("There's no price estimate for this house, so “cheaper than the original” is ignored.")
        else:
            results = results[results["usd_per_100ml"] < base_price]
    if max_price != "Any":
        results = results[results["usd_per_100ml"] <= max_price]
    if hide_same:
        results = results[results["Brand"] != base["Brand"]]
    results = results.head(12)
    if results.empty:
        st.info("No matches pass those filters. Loosen them to see more.")
        return

    rows = perfumes.loc[results["index"]].assign(match=results["Similarity (%)"].values)
    st.html(f"<p class='count'>{len(rows)} closest by note structure. Notes shared with {html.escape(nice(base['Perfume']))} are highlighted.</p>")
    render_grid(rows, lambda r: f"<div class='pf-match'>{r['match']:.0f}% match</div>", base_notes, base_price)
    st.caption("Prices are typical retail per 100 ml for each house, not live quotes, and individual lines vary. "
               "Use “Check prices” for current offers.")


MOLECULES = {
    "Vanillin": "COc1cc(C=O)ccc1O",
    "Limonene": "CC1=CCC(CC1)C(=C)C",
    "Menthol": "CC(C)C1CCC(C)CC1O",
    "Ambroxan": "CC1(C)CCCC2(C)C1CCC1(C)OCCC12",
    "Iso E Super": "CC(=O)C1(C)CC2=C(CCCC2(C)C)CC1C",
    "Hedione": "CCCCCC1C(CC(=O)OC)CCC1=O",
    "Galaxolide": "CC1COCc2cc3c(cc21)C(C)(C)C(C)C3(C)C",
    "Ethyl cinnamate (unseen)": "CCOC(=O)/C=C/c1ccccc1",
}


@st.cache_data(show_spinner=False)
def known_odors():
    """Canonical SMILES -> descriptor string for every training molecule."""
    df = pd.read_csv(ODOR_CSV, usecols=["nonStereoSMILES", "descriptors"])
    out = {}
    for smi, desc in zip(df["nonStereoSMILES"], df["descriptors"]):
        m = Chem.MolFromSmiles(smi)
        if m is not None:
            out[Chem.MolToSmiles(m)] = desc.replace(";", ", ")
    return out


def molecule_svg(mol):
    rdDepictor.Compute2DCoords(mol)
    drawer = rdMolDraw2D.MolDraw2DSVG(420, 300)
    opts = drawer.drawOptions()
    opts.clearBackground = False
    opts.bondLineWidth = 2
    opts.padding = 0.12
    drawer.DrawMolecule(mol)
    drawer.FinishDrawing()
    svg = drawer.GetDrawingText()
    # st.html sanitizes inline <svg>, so embed it as an image instead.
    return "data:image/svg+xml;base64," + base64.b64encode(svg.encode()).decode()


def descriptor_chart(df):
    """Predicted probability per descriptor, with a tick at how common it is in the training data."""
    order = df["descriptor"].tolist()
    base = alt.Chart(df).encode(y=alt.Y("descriptor:N", sort=order, title=None, axis=alt.Axis(labelOverlap=False)))
    bars = base.mark_bar(color=ACCENT, height={"band": 0.7}).encode(
        x=alt.X("probability:Q", title="Predicted probability", scale=alt.Scale(domain=[0, 1]), axis=alt.Axis(format="%")),
        tooltip=[alt.Tooltip("descriptor"), alt.Tooltip("probability", format=".0%"), alt.Tooltip("typical", title="share of all molecules", format=".0%")],
    )
    ticks = base.mark_tick(color=INK, thickness=2, size=16).encode(x="typical:Q")
    return (
        (bars + ticks).properties(height=28 * len(df) + 30)
        .configure(background="transparent")
        .configure_axis(labelColor=MUTED, titleColor=MUTED, gridColor=RULE, domainColor=RULE, tickColor=RULE,
                        labelFont="IBM Plex Sans", titleFont="IBM Plex Sans", labelFontSize=12, titleFontWeight="normal")
        .configure_view(strokeWidth=0)
    )


def page_predictor():
    metrics = load_metrics() or {}
    n_mol = metrics.get("n_molecules", 0)
    page_header(
        "Predict how a molecule smells",
        f"Enter a SMILES string. The model computes about 1,400 Mordred descriptors and scores 138 odor words "
        f"such as fruity, woody or musk. It learned from {n_mol:,} odorants described by perfumers in the "
        "GoodScents and Leffingwell catalogues.",
    )
    if not RDKIT_AVAILABLE:
        st.warning("RDKit is not installed in this environment, so structures can't be parsed. "
                   "Install the packages in requirements.txt to enable this page.")
        return

    if "smiles" not in st.session_state:
        st.session_state.smiles = MOLECULES["Vanillin"]

    def use_example():
        pick = st.session_state.mol_pick
        if pick:
            st.session_state.smiles = MOLECULES[pick]

    st.pills("Examples", list(MOLECULES), key="mol_pick", on_change=use_example)
    smiles = st.text_input("SMILES", key="smiles").strip()
    if not smiles:
        return
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        st.error("RDKit couldn't parse that SMILES string. Check brackets, ring closures and charges.")
        return

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.html(f"<div class='mol'><img src='{molecule_svg(Chem.Mol(mol))}' width='420' height='300' alt='2D structure'></div>")
        props = pd.DataFrame(
            [
                ("Formula", rdMolDescriptors.CalcMolFormula(mol)),
                ("Molecular weight", f"{Descriptors.MolWt(mol):.1f} g/mol"),
                ("logP (Crippen)", f"{Crippen.MolLogP(mol):.2f}"),
                ("Heavy atoms", str(mol.GetNumHeavyAtoms())),
                ("Rotatable bonds", str(rdMolDescriptors.CalcNumRotatableBonds(mol))),
                ("H-bond donors / acceptors", f"{rdMolDescriptors.CalcNumHBD(mol)} / {rdMolDescriptors.CalcNumHBA(mol)}"),
            ],
            columns=["Property", "Value"],
        )
        st.dataframe(props, hide_index=True, width="stretch")
        if Descriptors.MolWt(mol) > 300:
            st.caption("Most odorants weigh under 300 g/mol. Heavier molecules are usually not volatile enough to smell.")

    with right:
        if not PREDICT_AVAILABLE:
            st.warning("Mordred is not installed, so the model can't run. Install the packages in requirements.txt.")
            return
        try:
            with st.spinner("Computing descriptors…"):
                proba = predict_smiles_proba(smiles)
        except Exception as e:
            st.error(f"Prediction failed: {e}")
            return
        top3 = ", ".join(proba.index[:3])
        st.html(f"<div class='small'>Most likely smells</div><div class='verdict'>{html.escape(top3)}</div>")
        from predict import load_model
        prevalence = getattr(load_model(), "prevalence", {})
        top = proba.head(10).rename_axis("descriptor").reset_index(name="probability")
        top["typical"] = top["descriptor"].map(prevalence).fillna(0)
        st.altair_chart(descriptor_chart(top), width="stretch")
        st.caption("Bars are the model's probability. The black tick is how often that word describes a typical "
                   "molecule, so a bar well past its tick is the more telling signal.")
        known = known_odors().get(Chem.MolToSmiles(mol))
        if known:
            st.info(f"This molecule is in the training data, described as: {known}. Try one that isn't for a fair test.")


def page_model():
    page_header(
        "How the odor model works",
        "Training data, accuracy and the descriptors the model relies on. Every number below comes from "
        "5-fold cross-validation, so each molecule is scored by a model that never saw it.",
    )
    metrics = load_metrics()
    if metrics:
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Top-3 hit rate", f"{metrics['top3_hit_rate']:.0%}",
                  help="Share of molecules where at least one of the three highest-scored words is a true descriptor.")
        m2.metric("Baseline", f"{metrics['top3_hit_rate_baseline']:.0%}",
                  help="Hit rate from always guessing the three most common words (fruity, green, sweet).")
        m3.metric("Average ROC AUC", f"{metrics['macro_auc']:.2f}",
                  help="How well the model ranks molecules that have a word above ones that don't, averaged over all words. 0.5 is guessing, 1 is perfect.")
        m4.metric("Training molecules", f"{metrics['n_molecules']:,}")
        st.caption(f"{metrics['model']}. {metrics['n_features']:,} Mordred descriptors, {metrics['n_labels']} odor words, "
                   f"{metrics['cv_folds']}-fold cross-validation. Last trained {metrics['trained_at']}.")
    else:
        st.info("No metrics yet. Retrain the model below.")

    left, right = st.columns([1, 1], gap="large")
    with left:
        st.subheader("Accuracy for common words", anchor=False)
        if metrics:
            per = pd.DataFrame([{"word": k, "ROC AUC": v["auc"], "molecules": v["molecules"]} for k, v in metrics["per_label"].items()])
            per = per.sort_values("molecules", ascending=False).head(20)
            st.altair_chart(bar_chart(per, "ROC AUC", "word", "ROC AUC (out-of-fold)", 520, ".2f", [0.5, 1]), width="stretch")
            st.caption("The 20 most frequent odor words. Across all 138, chemically distinct smells such as "
                       "garlic, onion and popcorn are easiest; vague words like warm, weedy or dry are hardest.")
    with right:
        st.subheader("Descriptors the model leans on", anchor=False)
        if os.path.exists(IMPORTANCE_CSV):
            imp = pd.read_csv(IMPORTANCE_CSV).head(20)
            st.altair_chart(bar_chart(imp, "weight", "feature", "Mean absolute weight (logistic regression)", 520, ".3f"), width="stretch")
            st.caption("Names are Mordred descriptor codes; see the Mordred documentation for definitions.")

    with st.expander("Training molecules"):
        data = pd.read_csv(ODOR_CSV, usecols=["nonStereoSMILES", "descriptors"]).rename(
            columns={"nonStereoSMILES": "SMILES", "descriptors": "Odor descriptors"})
        data["Odor descriptors"] = data["Odor descriptors"].str.replace(";", ", ")
        st.dataframe(data, hide_index=True, width="stretch", height=360)
        st.caption("Curated GoodScents and Leffingwell data, as released with the Principal Odor Map paper "
                   "(Lee et al., Science 2023) via the OpenPOM project.")

    st.subheader("Retrain", anchor=False)
    st.write("Cross-validates and refits the model. Descriptors are cached, so only new molecules are computed. "
             "Takes a few minutes.")
    if st.button("Retrain the model", type="primary", disabled=not PREDICT_AVAILABLE):
        from pipeline import run_train_pipeline
        with st.status("Retraining…", expanded=True) as status:
            try:
                new = run_train_pipeline(progress=status.write)
                status.update(label=f"Done. Top-3 hit rate {new['top3_hit_rate']:.0%}.", state="complete")
            except Exception as e:
                status.update(label="Retraining failed", state="error")
                st.exception(e)
    if not PREDICT_AVAILABLE:
        st.caption("Retraining needs RDKit and Mordred, which aren't installed here.")


nav = st.navigation(
    [
        st.Page(page_browse, title="Browse", default=True),
        st.Page(page_search, title="Search", url_path="search"),
        st.Page(page_alternatives, title="Alternatives", url_path="alternatives"),
        st.Page(page_predictor, title="Odor predictor", url_path="predict"),
        st.Page(page_model, title="Model", url_path="model"),
    ],
    position="top",
)
nav.run()
