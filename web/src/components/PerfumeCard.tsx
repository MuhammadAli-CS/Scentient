import type { ReactNode } from "react";
import type { Perfume } from "../api/client";

function NoteList({ notes, highlight }: { notes: string[]; highlight?: Set<string> }) {
  if (notes.length === 0) return <span className="muted">not listed</span>;
  const shown = notes.slice(0, 6);
  return (
    <>
      {shown.map((n, i) => (
        <span key={n + i}>
          {i > 0 && ", "}
          {highlight?.has(n.toLowerCase()) ? <mark>{n}</mark> : n}
        </span>
      ))}
      {notes.length > 6 && <span className="muted"> +{notes.length - 6}</span>}
    </>
  );
}

function PriceLine({ perfume, saving }: { perfume: Perfume; saving?: number | null }) {
  const q = encodeURIComponent(`${perfume.brand} ${perfume.name} perfume`);
  return (
    <p className="price">
      {perfume.price ? (
        <span>
          ~<b>${Math.round(perfume.price.usd_per_100ml)}</b> per 100 ml · {perfume.price.tier}
        </span>
      ) : (
        <span>Price not estimated</span>
      )}
      {saving ? <span className="save">about ${Math.round(saving)} less</span> : null}
      <a href={`https://www.google.com/search?tbm=shop&q=${q}`} target="_blank" rel="noreferrer">
        Check prices
      </a>
    </p>
  );
}

export function PerfumeCard({
  perfume,
  aside,
  highlight,
  saving,
}: {
  perfume: Perfume;
  aside?: ReactNode;
  highlight?: Set<string>;
  saving?: number | null;
}) {
  const p = perfume;
  return (
    <article className="card">
      <header className="card-head">
        <h3>
          <a href={p.url} target="_blank" rel="noreferrer">
            {p.name}
          </a>
        </h3>
        {aside ?? (
          <span className="mono muted">
            <b>{p.rating_value.toFixed(2)}</b> / 5 · {p.rating_count.toLocaleString()} ratings
          </span>
        )}
      </header>
      <p className="meta">
        {p.brand}
        {p.year ? ` · ${p.year}` : ""} · {p.gender[0]?.toUpperCase() + p.gender.slice(1)}
      </p>
      <PriceLine perfume={p} saving={saving} />
      <dl className="notes">
        <dt>Top</dt>
        <dd>
          <NoteList notes={p.notes.top} highlight={highlight} />
        </dd>
        <dt>Heart</dt>
        <dd>
          <NoteList notes={p.notes.middle} highlight={highlight} />
        </dd>
        <dt>Base</dt>
        <dd>
          <NoteList notes={p.notes.base} highlight={highlight} />
        </dd>
      </dl>
      {p.accords.length > 0 && (
        <ul className="accords" aria-label="Main accords">
          {p.accords.map((a) => (
            <li key={a}>{a}</li>
          ))}
        </ul>
      )}
    </article>
  );
}

export function CardGrid({ children }: { children: ReactNode }) {
  return <div className="grid">{children}</div>;
}
