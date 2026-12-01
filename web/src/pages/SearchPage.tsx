import { useState } from "react";
import { useApi } from "../api/context";
import { CardGrid, PerfumeCard } from "../components/PerfumeCard";
import { Pills } from "../components/Pills";
import { ErrorBox, Loading } from "../components/Status";
import { useAsync, useDebounced } from "../hooks/useAsync";
import { SEARCH_EXAMPLES } from "./examples";

export function SearchPage() {
  const api = useApi();
  const [query, setQuery] = useState(SEARCH_EXAMPLES.Gourmand ?? "");
  const q = useDebounced(query.trim());
  const { data, error, loading } = useAsync(q ? (s) => api.search({ notes: q, min_ratings: 50, limit: 20 }, s) : null, [q]);
  const words = new Set(q.toLowerCase().split(/\s+/));
  const highlight = new Set(
    (data?.results ?? []).flatMap((r) =>
      [...r.perfume.notes.top, ...r.perfume.notes.middle, ...r.perfume.notes.base]
        .map((n) => n.toLowerCase())
        .filter((n) => n.split(/\s+/).some((w) => words.has(w))),
    ),
  );

  return (
    <section>
      <h1>Search by notes</h1>
      <p className="lede">
        Type the notes or accords you want. Results are ranked by TF-IDF similarity over each perfume's notes and main accords, so concrete words
        like “fig” or “incense” work better than moods.
      </p>
      <Pills label="Examples" options={Object.keys(SEARCH_EXAMPLES)} onPick={(k) => setQuery(SEARCH_EXAMPLES[k] ?? "")} />
      <label className="wide">
        Notes and accords
        <input value={query} onChange={(e) => setQuery(e.target.value)} maxLength={200} />
      </label>
      {error && <ErrorBox error={error} />}
      {loading && <Loading label="Searching…" />}
      {data && !loading && data.results.length === 0 && (
        <p className="status">None of those words appear in the note lists. Try specific notes such as rose, amber or cedar.</p>
      )}
      {data && data.results.length > 0 && (
        <>
          <p className="count">Top {data.results.length} matches. Notes containing your words are highlighted.</p>
          <CardGrid>
            {data.results.map((r) => (
              <PerfumeCard key={r.perfume.id} perfume={r.perfume} highlight={highlight} aside={<span className="score">{r.score.toFixed(2)}</span>} />
            ))}
          </CardGrid>
        </>
      )}
    </section>
  );
}
