import { useState, type FormEvent } from "react";
import type { ApiError, PredictResponse } from "../api/client";
import { useApi } from "../api/context";
import { Pills } from "../components/Pills";
import { ErrorBox, Loading } from "../components/Status";
import { useAsync } from "../hooks/useAsync";
import { MOLECULES } from "./examples";

const pct = (x: number) => `${Math.round(x * 100)}%`;

export function PredictPage() {
  const api = useApi();
  const [smiles, setSmiles] = useState(MOLECULES.Vanillin ?? "");
  const [result, setResult] = useState<PredictResponse | null>(null);
  const [error, setError] = useState<ApiError | null>(null);
  const [busy, setBusy] = useState(false);
  const model = useAsync((s) => api.modelMetrics(s), []);

  async function run(value: string) {
    setBusy(true);
    setError(null);
    try {
      setResult(await api.predict(value));
    } catch (e) {
      setResult(null);
      setError(e as ApiError);
    } finally {
      setBusy(false);
    }
  }
  const submit = (e: FormEvent) => {
    e.preventDefault();
    void run(smiles);
  };

  return (
    <section>
      <h1>Predict how a molecule smells</h1>
      <p className="lede">
        Enter a SMILES string. The model computes Mordred descriptors and scores 138 odor words such as fruity, woody or musk.
        {model.data &&
          ` It learned from ${model.data.n_molecules.toLocaleString()} odorants; for ${pct(model.data.top3_hit_rate)} of molecules it hasn't seen, at least one of its top three words is right (guessing the most common words gets ${pct(model.data.top3_hit_rate_baseline)}).`}
      </p>
      <Pills
        label="Examples"
        options={Object.keys(MOLECULES)}
        onPick={(k) => {
          const v = MOLECULES[k] ?? "";
          setSmiles(v);
          void run(v);
        }}
      />
      <form className="predict-form" onSubmit={submit}>
        <label className="wide">
          SMILES
          <input value={smiles} onChange={(e) => setSmiles(e.target.value)} maxLength={500} spellCheck={false} />
        </label>
        <button type="submit" disabled={busy || !smiles.trim()}>
          Predict
        </button>
      </form>
      {busy && <Loading label="Computing descriptors…" />}
      {error && <ErrorBox error={error} />}
      {result && !busy && (
        <div className="prediction">
          <p className="small">Most likely smells</p>
          <p className="verdict">{result.top_descriptors.join(", ")}</p>
          {result.known_descriptors && (
            <p className="small">
              This molecule is in the training data, described as: {result.known_descriptors.join(", ")}. Try one that isn't for a fair test.
            </p>
          )}
          <ul className="bars" aria-label="Descriptor probabilities">
            {result.descriptors.slice(0, 10).map((d) => (
              <li key={d.descriptor}>
                <span>{d.descriptor}</span>
                <span className="bar" title={`${pct(d.typical)} of all molecules have this descriptor`}>
                  <span style={{ width: pct(d.probability) }} />
                  <i style={{ left: pct(d.typical) }} />
                </span>
                <span className="mono">{pct(d.probability)}</span>
              </li>
            ))}
          </ul>
          <p className="small">The dark tick is how often a word describes a typical molecule; a bar well past its tick is the telling signal.</p>
        </div>
      )}
      {model.data && (
        <p className="small footnote">
          Model {model.data.artifact.sha256} · trained {model.data.trained_at}
        </p>
      )}
    </section>
  );
}
