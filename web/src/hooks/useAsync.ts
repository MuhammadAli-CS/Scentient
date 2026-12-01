import { useEffect, useState } from "react";
import { ApiError } from "../api/client";

export type AsyncState<T> = { data: T | null; error: ApiError | null; loading: boolean };

type Result<T> = { key: string; data: T | null; error: ApiError | null };

/**
 * Run `fn` whenever `key` changes, cancelling the previous call. Pass `fn = null` to skip.
 * While a new call is in flight, `data` keeps the previous result so lists don't flash empty.
 */
export function useAsync<T>(fn: ((signal: AbortSignal) => Promise<T>) | null, key: unknown[]): AsyncState<T> {
  const k = JSON.stringify(key);
  const [result, setResult] = useState<Result<T> | null>(null);
  const enabled = fn !== null;

  useEffect(() => {
    if (!fn) return;
    const controller = new AbortController();
    fn(controller.signal).then(
      (data) => setResult({ key: k, data, error: null }),
      (e: unknown) => {
        if (controller.signal.aborted) return;
        const err = e instanceof ApiError ? e : new ApiError(0, "Unexpected error", null);
        setResult({ key: k, data: null, error: err });
      },
    );
    return () => controller.abort();
    // `fn` is recreated every render; `k` captures everything it depends on.
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [k, enabled]);

  if (!enabled) return { data: null, error: null, loading: false };
  const current = result?.key === k ? result : null;
  return {
    data: current ? current.data : (result?.data ?? null),
    error: current?.error ?? null,
    loading: current === null,
  };
}

export function useDebounced<T>(value: T, ms = 300): T {
  const [v, setV] = useState(value);
  useEffect(() => {
    const t = setTimeout(() => setV(value), ms);
    return () => clearTimeout(t);
  }, [value, ms]);
  return v;
}
