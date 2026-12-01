import { useState } from "react";
import { useApi } from "../api/context";
import type { ListParams, PriceTier } from "../api/client";
import { CardGrid, PerfumeCard } from "../components/PerfumeCard";
import { ErrorBox, Loading } from "../components/Status";
import { useAsync, useDebounced } from "../hooks/useAsync";

type Audience = NonNullable<ListParams["audience"]>;
type Sort = NonNullable<ListParams["sort"]>;
const PAGE_SIZE = 20;

export function BrowsePage() {
  const api = useApi();
  const [note, setNote] = useState("");
  const [house, setHouse] = useState("");
  const [audience, setAudience] = useState<Audience | "">("");
  const [sort, setSort] = useState<Sort>("most_rated");
  const [minRating, setMinRating] = useState(3.5);
  const [tier, setTier] = useState<PriceTier | "">("");
  const [page, setPage] = useState(1);
  const dNote = useDebounced(note);
  const dHouse = useDebounced(house);

  const params: ListParams = {
    note: dNote || undefined,
    house: dHouse || undefined,
    audience: audience || undefined,
    tier: tier ? [tier] : undefined,
    sort,
    min_rating: minRating,
    min_ratings: 50,
    page,
    page_size: PAGE_SIZE,
  };
  const { data, error, loading } = useAsync((s) => api.listPerfumes(params, s), [dNote, dHouse, audience, tier, sort, minRating, page]);
  const reset = <T,>(set: (v: T) => void) => (v: T) => {
    set(v);
    setPage(1);
  };

  return (
    <section>
      <h1>Browse the catalogue</h1>
      <p className="lede">Filter the Fragrantica catalogue by note, house, audience or rating. Each name links to its Fragrantica page.</p>
      <form className="filters" onSubmit={(e) => e.preventDefault()}>
        <label>
          Contains note
          <input value={note} placeholder="oud, iris, fig…" onChange={(e) => reset(setNote)(e.target.value)} />
        </label>
        <label>
          House
          <input value={house} placeholder="Guerlain, Lattafa…" onChange={(e) => reset(setHouse)(e.target.value)} />
        </label>
        <label>
          For
          <select value={audience} onChange={(e) => reset(setAudience)(e.target.value as Audience | "")}>
            <option value="">Anyone</option>
            <option value="women">Women</option>
            <option value="men">Men</option>
            <option value="unisex">Unisex</option>
          </select>
        </label>
        <label>
          Sort by
          <select value={sort} onChange={(e) => reset(setSort)(e.target.value as Sort)}>
            <option value="most_rated">Most rated</option>
            <option value="highest_rated">Highest rated</option>
            <option value="newest">Newest</option>
            <option value="cheapest">Cheapest</option>
          </select>
        </label>
        <label>
          Price tier
          <select value={tier} onChange={(e) => reset(setTier)(e.target.value as PriceTier | "")}>
            <option value="">Any price</option>
            {(["Budget", "Mid-range", "Designer", "Niche", "Luxury niche"] as const).map((t) => (
              <option key={t} value={t}>
                {t}
              </option>
            ))}
          </select>
        </label>
        <label>
          Minimum rating: {minRating.toFixed(1)}
          <input type="range" min={0} max={5} step={0.1} value={minRating} onChange={(e) => reset(setMinRating)(Number(e.target.value))} />
        </label>
      </form>
      {error && <ErrorBox error={error} />}
      {loading && !data && <Loading />}
      {data && (
        <>
          <div className="toolbar">
            <p className="count">
              {data.total.toLocaleString()} perfumes{data.total > 0 && ` · page ${data.page} of ${data.pages.toLocaleString()}`}
              {loading && " · updating…"}
            </p>
            <div className="pager">
              <button type="button" disabled={page <= 1} onClick={() => setPage(page - 1)}>
                Previous
              </button>
              <button type="button" disabled={page >= data.pages} onClick={() => setPage(page + 1)}>
                Next
              </button>
            </div>
          </div>
          {data.total === 0 ? (
            <p className="status">Nothing matches those filters. Try a lower rating.</p>
          ) : (
            <CardGrid>
              {data.items.map((p) => (
                <PerfumeCard key={p.id} perfume={p} />
              ))}
            </CardGrid>
          )}
        </>
      )}
    </section>
  );
}
