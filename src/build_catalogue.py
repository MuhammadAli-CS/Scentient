"""Build data/perfumes.csv from the two Fragrantica scrapes in data/.

fragrantica_cleaned.csv (24k rows) already has parsed note layers.
fragrantica_perfumes.csv (70k rows) only has notes inside a free-text
description, e.g. "Top notes are Lemon and Mint; middle notes are ...".
This parses those descriptions and adds every perfume that lists at least
one note, keeping the cleaned rows as they are.
"""
import ast
import logging
import os
import re

import pandas as pd

from paths import DATA_DIR, PERFUMES_CSV

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

RAW_CSV = os.path.join(DATA_DIR, "fragrantica_perfumes.csv")
CLEANED_CSV = os.path.join(DATA_DIR, "fragrantica_cleaned.csv")
COLUMNS = ["url", "Perfume", "Brand", "Country", "Gender", "Rating Value", "Rating Count", "Year",
           "Top", "Middle", "Base", "Perfumer1", "Perfumer2",
           "mainaccord1", "mainaccord2", "mainaccord3", "mainaccord4", "mainaccord5"]

LAYER_RE = re.compile(r"\b(top|middle|base) notes? (?:is|are) (.+?)(?:;|\.(?:\s|$)|$)", re.I)
FLAT_RE = re.compile(r"\b(?:fragrance |the )?notes? (?:is|are|include) (.+?)(?:;|\.(?:\s|$)|$)", re.I)
YEAR_RE = re.compile(r"launched in (\d{4})")
URL_RE = re.compile(r"/perfume/([^/]+)/(.+)-\d+\.html", re.I)
GENDER = {"for women": "women", "for men": "men", "for women and men": "unisex"}


def split_notes(text):
    parts = re.split(r",\s*|\s+and\s+", text.strip())
    return ", ".join(p.strip().lower() for p in parts if p.strip())


def parse_description(desc):
    layers = {"top": "", "middle": "", "base": ""}
    if not isinstance(desc, str):
        return layers
    found = False
    for layer, notes in LAYER_RE.findall(desc):
        layers[layer.lower()] = split_notes(notes)
        found = True
    if not found:
        m = FLAT_RE.search(desc)
        if m:  # unlayered list: treat as heart notes
            layers["middle"] = split_notes(m.group(1))
    return layers


def parse_raw(raw):
    slug = raw["url"].str.extract(URL_RE)
    out = pd.DataFrame({
        "url": raw["url"],
        "Brand": slug[0].str.lower(),
        "Perfume": slug[1].str.lower(),
        "Country": "",
        "Gender": raw["Gender"].map(GENDER).fillna("unisex"),
        "Rating Value": raw["Rating Value"],
        "Rating Count": raw["Rating Count"],
        "Year": raw["Description"].str.extract(YEAR_RE)[0],
    })
    layers = raw["Description"].apply(parse_description)
    out["Top"] = layers.str["top"]
    out["Middle"] = layers.str["middle"]
    out["Base"] = layers.str["base"]

    def listify(v):
        try:
            return ast.literal_eval(v) if isinstance(v, str) else []
        except (ValueError, SyntaxError):
            return []

    perfumers = raw["Perfumers"].apply(listify)
    out["Perfumer1"] = perfumers.str[0]
    out["Perfumer2"] = perfumers.str[1]
    accords = raw["Main Accords"].apply(listify)
    for i in range(5):
        out[f"mainaccord{i + 1}"] = accords.str[i]
    has_notes = (out["Top"] != "") | (out["Middle"] != "") | (out["Base"] != "")
    return out[has_notes & out["Brand"].notna()]


def build_catalogue(output_csv=PERFUMES_CSV):
    cleaned = pd.read_csv(CLEANED_CSV, sep=";")
    raw = pd.read_csv(RAW_CSV).drop_duplicates("url")
    parsed = parse_raw(raw)
    known = set(cleaned["url"].str.lower())
    extra = parsed[~parsed["url"].str.lower().isin(known)]
    cleaned["Rating Value"] = cleaned["Rating Value"].astype(str).str.replace(",", ".")
    merged = pd.concat([cleaned[COLUMNS], extra[COLUMNS]], ignore_index=True)
    for col in ["Top", "Middle", "Base"]:
        merged[col] = merged[col].replace("", pd.NA)
    merged.to_csv(output_csv, sep=";", index=False)
    logging.info(f"{len(cleaned):,} cleaned + {len(extra):,} parsed from descriptions = {len(merged):,} perfumes -> {output_csv}")
    return merged


if __name__ == "__main__":
    build_catalogue()
