import { useState } from "react";
import { useApi } from "../api/context";
import { CardGrid, PerfumeCard } from "../components/PerfumeCard";
import { Pills } from "../components/Pills";
import { ErrorBox, Loading } from "../components/Status";
import { useAsync, useDebounced } from "../hooks/useAsync";
import { DUPE_EXAMPLES as EXAMPLES } from "./examples";

export function AlternativesPage() {
  const api = useApi();
  const [query, setQuery] = useState(EXAMPLES["Baccarat Rouge 540"] ?? "");
  // A pick made from the dropdown applies to the query it was made for; a new query falls back to the best match.
  const [userPick, setUserPick] = useState<{ q: string; id: number } | null>(null);
  const [clonesOnly, setClonesOnly] = useState(false);
  const [hideSameHouse, setHideSameHouse] = useState(true);
  const q = useDebounced(query.trim());

  const matches = useAsync(q ? (s) => api.match(q, 8, s) : null, [q]);
  const picked = userPick?.q === q ? userPick.id : (matches.data?.[0]?.id ?? null);
  const alts = useAsync(
    picked !== null ? (s) => api.alternatives(picked, { limit: 12, clones_only: clonesOnly, hide_same_house: hideSameHouse }, s) : null,
    [picked, clonesOnly, hideSameHouse],
  );
  const base = alts.data?.base;
  const baseNotes = new Set(base ? [...base.notes.top, ...base.notes.middle, ...base.notes.base].map((n) => n.toLowerCase()) : []);

  return (
    <section>
      <h1>Find alternatives</h1>
      <p className="lede">
        Pick a perfume and get others with a similar note structure. Rare notes count for more than common ones, a note in the same layer scores higher
        than one in a different layer, and the same house's flankers are pushed down.
      </p>
      <Pills label="Examples" options={Object.keys(EXAMPLES)} onPick={(k) => setQuery(EXAMPLES[k] ?? "")} />
      <div className="filters">
        <label>
          Perfume name
          <input value={query} onChange={(e) => setQuery(e.target.value)} maxLength={100} />
        </label>
        <label>
          Closest catalogue entries
          <select value={picked ?? ""} onChange={(e) => setUserPick({ q, id: Number(e.target.value) })} disabled={!matches.data?.length}>
            {(matches.data ?? []).map((m) => (
              <option key={m.id} value={m.id}>
                {m.label}
              </option>
            ))}
          </select>
        </label>
        <label className="check">
          <input type="checkbox" checked={clonesOnly} onChange={(e) => setClonesOnly(e.target.checked)} /> Clone houses only
        </label>
        <label className="check">
          <input type="checkbox" checked={hideSameHouse} onChange={(e) => setHideSameHouse(e.target.checked)} /> Hide the same house
        </label>
      </div>
      {matches.error && <ErrorBox error={matches.error} />}
      {alts.error && <ErrorBox error={alts.error} />}
      {(matches.loading || alts.loading) && <Loading label="Comparing against the catalogue…" />}
      {base && !alts.loading && (
        <>
          <p className="count">Your pick</p>
          <PerfumeCard perfume={base} />
          <p className="count">
            {alts.data?.results.length ?? 0} closest by note structure. Notes shared with {base.name} are highlighted.
          </p>
          <CardGrid>
            {alts.data?.results.map((r) => (
              <PerfumeCard
                key={r.perfume.id}
                perfume={r.perfume}
                highlight={baseNotes}
                aside={<span className="score">{Math.round(r.similarity)}% match</span>}
              />
            ))}
          </CardGrid>
        </>
      )}
    </section>
  );
}
