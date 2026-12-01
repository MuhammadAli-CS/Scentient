import logging
import re

import numpy as np
import pandas as pd
from scipy import sparse
from collections import Counter
try:
    from rapidfuzz import fuzz, process
    RAPIDFUZZ_AVAILABLE = True
except ImportError:
    RAPIDFUZZ_AVAILABLE = False
    process = None
    fuzz = None

logging.basicConfig(level=logging.INFO, format='%(levelname)s: %(message)s')

SYNONYMS = {
    "bourbon vanilla": "vanilla", "madagascar vanilla": "vanilla", "vanilla absolute": "vanilla",
    "ambergris": "amber", "amberwood": "amber", "amber resin": "amber",
    "rose de mai": "rose", "damask rose": "rose", "turkish rose": "rose", "bulgarian rose": "rose",
    "tonka bean": "tonka", "benzoin resin": "benzoin", "white musk": "musk",
    "musk ketone": "musk", "cacao": "chocolate", "cocoa": "chocolate",
    "oud wood": "oud", "agarwood": "oud", "patchouli leaf": "patchouli",
    "cashmeran": "cashmere wood", "sandalwood oil": "sandalwood", "vetiver oil": "vetiver",
    "green apple": "apple", "bergamot peel": "bergamot", "lemon zest": "lemon",
    "mandarin orange": "mandarin", "tangerine": "mandarin", "orange blossom absolute": "orange blossom",
    "pink peppercorn": "pink pepper", "pepper essence": "pepper"
}

# Product formats that share a name with the perfume but are not the perfume itself.
NON_PERFUME_WORDS = ("hair mist", "body mist", "body lotion", "shower gel", "deodorant",
                     "body cream", "after shave", "aftershave", "soap", "candle", "body spray",
                     "hair perfume", "body oil", "bath")

# Shorthand people type for houses and famous perfumes, expanded before matching.
ALIASES = {
    "ysl": "yves saint laurent", "mfk": "maison francis kurkdjian", "pdm": "parfums de marly",
    "tf": "tom ford", "ch": "carolina herrera", "jpg": "jean paul gaultier", "cdg": "comme des garcons",
    "d&g": "dolce gabbana", "dg": "dolce gabbana", "ga": "giorgio armani", "armani": "giorgio armani",
    "br540": "baccarat rouge 540", "br": "baccarat rouge", "cdnim": "club de nuit intense man",
    "adg": "acqua di gio", "bdc": "bleu de chanel", "lnde": "la nuit de l homme",
    "no5": "no 5", "n5": "no 5", "jadore": "j adore", "lhomme": "l homme",
}
# Multi-word shorthand, replaced on the whole query before splitting into words.
PHRASE_ALIASES = {"one million": "1 million", "number 5": "no 5", "no. 5": "no 5"}

TOKEN_RE = re.compile(r"[a-z0-9]+")

DUPE_BRANDS = ["lattafa", "armaf", "afnan", "fragrance world", "maison alhambra", "zara", "paris corner",
               "alexandria fragrances", "dua fragrances", "la rive", "orientica", "french avenue", "rayhaan",
               "emper", "ard al zaafaran", "khadlaj", "sapil", "in the box", "flavia", "parfums vintage",
               "club de nuit", "al wataniah", "milestone", "reyane tradition"]


def is_clone_house(brand_slug):
    """Catalogue slugs carry suffixes ("lattafa-perfumes"), so match on prefix."""
    b = str(brand_slug).lower().replace("-", " ")
    return any(b == d or b.startswith(d + " ") for d in DUPE_BRANDS)

class DupeFinder:
    def __init__(self, data_path=None, df=None):
        """Load from a ';'-separated CSV, or take an already-loaded catalogue as `df`.

        `df` must have the CSV's column names (Perfume, Brand, Gender, Top, Middle,
        Base, mainaccord1..5, Rating Value, Rating Count, Year, url). The API passes
        rows read from Postgres this way.
        """
        if df is not None:
            self.df = df.copy()
        else:
            if data_path is None:
                from paths import PERFUMES_CSV
                data_path = PERFUMES_CSV
            logging.info(f"Loading fragrance dataset from {data_path}")
            self.df = pd.read_csv(data_path, sep=';', low_memory=False)
        if 'Rating Value' in self.df.columns:
            self.df['Rating Value'] = pd.to_numeric(
                self.df['Rating Value'].astype(str).str.replace(',', '.'),
                errors='coerce'
            ).fillna(0.0)
        self.df['Rating Count'] = pd.to_numeric(
            self.df['Rating Count'].astype(str).str.replace(',', ''), errors='coerce'
        ).fillna(0)
        self.df = self.df.reset_index(drop=True)
        self._prepare_data()

    def _clean_and_split(self, text):
        if pd.isna(text):
            return []
        return [x.strip().lower() for x in str(text).split(',')]

    def _normalize_notes(self, note_list):
        normalized = []
        for note in note_list:
            note_clean = note.strip().lower()
            normalized.append(SYNONYMS.get(note_clean, note_clean))
        return list(set(normalized)) # Remove duplicates within layer

    def _prepare_data(self):
        logging.info("Preprocessing notes and accords...")
        
        # Parse notes
        for col in ['Top', 'Middle', 'Base']:
            self.df[col] = self.df[col].apply(self._clean_and_split).apply(self._normalize_notes)
        self.df['All_Notes'] = self.df['Top'] + self.df['Middle'] + self.df['Base']

        # Parse accords
        accord_cols = ['mainaccord1','mainaccord2','mainaccord3','mainaccord4','mainaccord5']
        self.df['Accords'] = self.df[accord_cols].apply(lambda x: [str(i).lower() for i in x if pd.notna(i)], axis=1)

        # Compute rarity weights
        all_notes = []
        for col in ['Top', 'Middle', 'Base']:
            all_notes.extend([note for notes in self.df[col] for note in notes])
        
        freq = Counter(all_notes)
        max_freq = max(freq.values())
        # Use log scale so super rare notes don't completely dominate the result, but still matter heavily
        self.rarity_weights = {note: np.log(1 + (max_freq / count)) for note, count in freq.items()}
        
        # Search key
        self.df['SearchKey'] = (
            self.df['Brand'].str.lower().str.replace("-", " ") + " "
            + self.df['Perfume'].str.lower().str.replace("-", " ")
        )
        self._is_variant = self.df['SearchKey'].apply(lambda k: any(w in k for w in NON_PERFUME_WORDS))
        self._build_note_matrices()

    def _build_note_matrices(self):
        """Sparse perfume x note matrices so one comparison scores the whole catalogue at once."""
        vocab = {}
        for col in ['Top', 'Middle', 'Base']:
            for notes in self.df[col]:
                for n in notes:
                    vocab.setdefault(n, len(vocab))
        self._note_vocab = vocab
        n_rows, n_notes = len(self.df), len(vocab)

        def matrix(lists, index):
            rows, cols = [], []
            for r, items in enumerate(lists):
                for it in set(items):
                    if it in index:
                        rows.append(r)
                        cols.append(index[it])
            data = np.ones(len(rows), dtype=np.float64)
            return sparse.csr_matrix((data, (rows, cols)), shape=(len(lists), len(index)))

        # Per-perfume attributes the scorer reads on every call, computed once.
        self._brands = self.df['Brand'].astype(str).str.strip().str.lower().to_numpy()
        self._clone = np.array([is_clone_house(b) for b in self._brands])
        self._gender = self.df['Gender'].to_numpy()
        self._search_keys = self.df['SearchKey'].to_numpy()
        self._variant_mask = self._is_variant.to_numpy()

        self._layers = [matrix(self.df[c], vocab) for c in ['Top', 'Middle', 'Base']]
        all_rows = (self._layers[0] + self._layers[1] + self._layers[2]).sign()
        self._all_notes_rows = all_rows.tocsr()          # fast row reads (one perfume's notes)
        self._all_notes = all_rows.tocsc()               # fast column reads (who has note n)
        self._layer_rows = [m.tocsr() for m in self._layers]
        self._layers = [m.tocsc() for m in self._layers]
        self._weights = np.array([self.rarity_weights.get(n, 1.0) for n in vocab], dtype=np.float64)
        self._weight_sum = np.asarray(self._all_notes @ self._weights).ravel()

        accord_index = {}
        for accs in self.df['Accords']:
            for a in accs:
                accord_index.setdefault(a, len(accord_index))
        self._accords = matrix(self.df['Accords'], accord_index)
        self._accord_count = np.asarray(self._accords.sum(axis=1)).ravel()
        assert n_rows == self._all_notes.shape[0] and n_notes == len(self._weights)

    def _build_name_index(self):
        """Tokenize every brand and perfume name once, over a shared vocabulary."""
        vocab = {}

        def ids(text):
            return np.array([vocab.setdefault(t, len(vocab)) for t in TOKEN_RE.findall(str(text).lower())], dtype=np.int32)

        self._brand_tok = [ids(b) for b in self.df['Brand']]
        self._perf_tok = [ids(p) for p in self.df['Perfume']]
        self._all_tok = [np.concatenate([b, p]) for b, p in zip(self._brand_tok, self._perf_tok)]
        self._vocab = list(vocab)
        counts = self.df['Rating Count'].to_numpy(dtype=float)
        # Up to 4 points for popularity, so among near-equal matches the well-known perfume wins.
        self._pop_bonus = 4 * np.log1p(counts) / np.log1p(counts.max())

    @staticmethod
    def _query_tokens(query):
        text = str(query).lower().replace("-", " ").replace("'", " ").replace("’", " ")
        for phrase, repl in PHRASE_ALIASES.items():
            text = text.replace(phrase, repl)
        words = []
        for w in text.split():
            words.extend(ALIASES.get(w, w).split())
        return [t for w in words for t in TOKEN_RE.findall(w)]

    def search(self, query, limit=8):
        """Rank catalogue entries for a free-text name, tolerating typos and shorthand.

        Each typed word is fuzzy-matched to the closest word in the entry's brand or
        name, and the entry's own name words must be covered by what was typed.
        So "dior savage" finds Sauvage (savage ~ sauvage), not "Dior" by Dior, which
        only matches one of the two words. Hair mists and lotions are demoted, and a
        small popularity bonus breaks near-ties.
        """
        if not RAPIDFUZZ_AVAILABLE:
            raise ImportError("rapidfuzz is required for dupe finding. Install it with: pip install rapidfuzz")
        q = self._query_tokens(query)
        if not q:
            return []
        if not hasattr(self, '_vocab'):
            self._build_name_index()

        # sim[i, v]: similarity of query word i to vocabulary word v (0-100).
        sim = process.cdist(q, self._vocab, scorer=fuzz.ratio, dtype=np.float32)
        for i, t in enumerate(q):
            if len(t) >= 4:  # a typed prefix of a longer word ("bacc" -> "baccarat") counts as close
                prefixed = [v for v, w in enumerate(self._vocab) if w.startswith(t)]
                sim[i, prefixed] = np.maximum(sim[i, prefixed], 90)
        best_for_vocab = sim.max(axis=0)

        n = len(self.df)
        q_cov = np.zeros(n, dtype=np.float32)
        p_cov = np.zeros(n, dtype=np.float32)
        for r in range(n):
            toks = self._all_tok[r]
            if len(toks):
                q_cov[r] = sim[:, toks].max(axis=1).mean()
            pt = self._perf_tok[r]
            if len(pt):
                p_cov[r] = best_for_vocab[pt].mean()

        score = 0.7 * q_cov + 0.3 * p_cov + self._pop_bonus
        wants_variant = any(w in " ".join(q) for w in ("mist", "lotion", "gel", "deodorant", "soap", "candle", "oil"))
        if not wants_variant:
            score = score - 8 * self._is_variant.to_numpy()

        top = np.argpartition(-score, min(limit, n - 1))[:limit]
        top = top[np.argsort(-score[top])]
        return [(int(i), float(min(100.0, 0.7 * q_cov[i] + 0.3 * p_cov[i]))) for i in top]

    def describe(self, idx):
        row = self.df.iloc[idx]
        name = f"{str(row['Perfume']).replace('-', ' ').title()} by {str(row['Brand']).replace('-', ' ').title()}"
        year = pd.to_numeric(row.get('Year'), errors='coerce')
        extra = [str(int(year))] if pd.notna(year) else []
        extra.append(str(row['Gender']).lower())
        return f"{name} ({', '.join(extra)})"

    def _calculate_cross_layer_sim(self, notes_a, notes_b):
        """
        Calculates similarity with cross-layer penalties.
        Matches in the exact same layer (top-top) = 1.0 weight
        Matches across layers (top-base) = 0.6 weight
        """
        score = 0
        max_score = 0
        cross_penalty = 0.6
        
        # Get unique sets of all notes present
        all_notes_a = set(notes_a['top'] + notes_a['mid'] + notes_a['base'])
        all_notes_b = set(notes_b['top'] + notes_b['mid'] + notes_b['base'])
        
        for note in all_notes_a:
            w = self.rarity_weights.get(note, 1.0)
            max_score += w
            
            if note in all_notes_b:
                # Find best matching layer
                best_match = 0
                for layer in ['top', 'mid', 'base']:
                    if note in notes_a[layer]:
                        if note in notes_b[layer]:
                            best_match = max(best_match, 1.0)
                        elif note in all_notes_b:
                            best_match = max(best_match, cross_penalty)
                score += w * best_match

        # Add remaining notes in B to max_score as penalty for missing notes
        for note in all_notes_b:
            if note not in all_notes_a:
                max_score += self.rarity_weights.get(note, 1.0)
                
        return score / max_score if max_score > 0 else 0

    def _calculate_accord_sim(self, accords_a, accords_b):
        if not accords_a or not accords_b:
            return 0
        union = len(set(accords_a) | set(accords_b))
        return len(set(accords_a) & set(accords_b)) / union if union > 0 else 0

    def find_dupes(self, query=None, top_n=10, note_weight=0.75, accord_weight=0.25, base_idx=None):
        """Return the closest perfumes to `query`, or to the row at `base_idx` if given.

        Note similarity: each of the base perfume's notes earns its rarity weight
        if the candidate has it in the same layer, 60% of it if only in another
        layer. That is divided by the total weight of both perfumes' notes, so
        notes the candidate adds also count against it. Accords use Jaccard.
        """
        if base_idx is None:
            matches = self.search(query, limit=1)
            if not matches:
                logging.warning(f"No match found for query: {query}")
                return None
            idx, confidence = matches[0]
        else:
            idx, confidence = base_idx, 100.0
        base = self.df.iloc[idx]
        logging.info(f"Matched input to: {base['Perfume']} by {base['Brand']} (Confidence: {confidence:.1f}%)")

        a_notes = np.sort(self._all_notes_rows[idx].indices)
        if len(a_notes) == 0:
            return pd.DataFrame()
        w = self._weights[a_notes]

        same = np.zeros((len(self.df), len(a_notes)), dtype=bool)
        for layer, layer_rows in zip(self._layers, self._layer_rows):
            in_a = np.isin(a_notes, layer_rows[idx].indices)
            if in_a.any():
                cols = a_notes[in_a]
                same[:, in_a] |= layer[:, cols].toarray() > 0
        anywhere = self._all_notes[:, a_notes].toarray() > 0
        credit = np.where(same, 1.0, np.where(anywhere, 0.6, 0.0))
        score = credit @ w
        # Union weight: A's notes plus the candidate's notes that A doesn't have.
        max_score = w.sum() + self._weight_sum - anywhere @ w
        note_sim = np.divide(score, max_score, out=np.zeros_like(score), where=max_score > 0)

        a_acc = self._accords.tocsr()[idx]
        inter = np.asarray((self._accords @ a_acc.T).todense()).ravel()
        union = self._accord_count + a_acc.sum() - inter
        accord_sim = np.divide(inter, union, out=np.zeros_like(inter, dtype=float), where=union > 0)
        if a_acc.sum() == 0:
            accord_sim[:] = 0

        sim = note_sim * note_weight + accord_sim * accord_weight
        brand_a = str(base['Brand']).strip().lower()
        same_brand = self._brands == brand_a
        clone = self._clone
        sim = sim * np.where(same_brand, 0.9, np.where(clone, 1.08, 1.0))   # flanker penalty / clone boost
        sim = sim * np.where(self._gender == base['Gender'], 1.05, 1.0)

        # Exclude the perfume itself and its own hair mists / lotions.
        sim[idx] = -1
        # Only the few hair mists / lotions need a substring check, not the whole catalogue.
        own_variant = np.zeros(len(self.df), dtype=bool)
        variants = np.flatnonzero(self._variant_mask)
        own_variant[variants] = [base['SearchKey'] in self._search_keys[v] for v in variants]
        sim[own_variant] = -1

        # Rank on the rounded percentage with a stable sort, so ties keep catalogue order
        # (exactly what the original row-by-row loop did).
        candidates = np.flatnonzero(sim >= 0)
        pct = np.round(np.minimum(sim[candidates] * 100, 100), 2)
        order = candidates[np.argsort(-pct, kind="stable")][:top_n]
        order = order[sim[order] > 0]
        rows = self.df.iloc[order]
        return pd.DataFrame({
            'index': order,
            'Perfume': rows['Perfume'].to_numpy(),
            'Brand': rows['Brand'].to_numpy(),
            'Year': rows['Year'].to_numpy(),
            'Gender': rows['Gender'].to_numpy(),
            'Similarity (%)': np.round(np.minimum(sim[order] * 100, 100), 2),
            'Rating Value': rows['Rating Value'].to_numpy(),
            'url': rows['url'].to_numpy(),
        })

if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1:
        query = sys.argv[1]
        finder = DupeFinder()
        dupes = finder.find_dupes(query)
        if dupes is not None:
            print(f"\nTop matches for '{query}':\n")
            print(dupes[['Perfume', 'Brand', 'Similarity (%)', 'Rating Value', 'Gender']].to_string(index=False))
    else:
        print("Usage: python dupe_finder.py <perfume_name>")
