import { useState, type FormEvent } from "react";
import type { ApiError, PredictResponse } from "../api/client";
import { useApi } from "../api/context";
import { Pills } from "../components/Pills";
import { ErrorBox, Loading } from "../components/Status";
import { useAsync } from "../hooks/useAsync";
import { MOLECULES } from "./examples";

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
      <h1>Predict an odor from structure</h1>
      <p className="lede">
        Enter a SMILES string. The model computes Mordred descriptors and a random forest assigns one of eleven odor families.
        {model.data &&
          ` It was trained on ${model.data.n_molecules} molecules, with ${Math.round(model.data.cv_accuracy * 100)}% cross-validated accuracy (chance is ${Math.round(model.data.chance_accuracy * 100)}%), so treat the output as a rough guess.`}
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
          <p className="small">Most likely family</p>
          <p className="verdict">{result.family}</p>
          {result.in_training_set && (
            <p className="small">This is {result.in_training_set}, which is in the training set. Try an unseen molecule for a fair test.</p>
          )}
          <ul className="bars" aria-label="Class probabilities">
            {result.probabilities.slice(0, 6).map((p) => (
              <li key={p.family}>
                <span>{p.family}</span>
                <span className="bar">
                  <span style={{ width: `${Math.round(p.probability * 100)}%` }} />
                </span>
                <span className="mono">{Math.round(p.probability * 100)}%</span>
              </li>
            ))}
          </ul>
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
