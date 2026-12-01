import type { components, paths } from "./schema";

type Schemas = components["schemas"];
export type Perfume = Schemas["PerfumeOut"];
export type PerfumePage = Schemas["PerfumePage"];
export type SearchResponse = Schemas["SearchResponse"];
export type AlternativesResponse = Schemas["AlternativesResponse"];
export type MatchHit = Schemas["MatchHit"];
export type PredictResponse = Schemas["PredictResponse"];
export type ModelMetrics = Schemas["ModelMetrics"];
export type Health = Schemas["Health"];
export type PriceTier = Schemas["Price"]["tier"];

type QueryOf<P extends keyof paths> = paths[P] extends { get: { parameters: { query?: infer Q } } } ? Q : never;
export type ListParams = NonNullable<QueryOf<"/perfumes">>;
export type SearchParams = NonNullable<QueryOf<"/search">>;
export type AlternativesParams = Omit<NonNullable<QueryOf<"/perfumes/{perfume_id}/alternatives">>, never>;

/** An HTTP error from the API, with FastAPI's detail turned into one readable sentence. */
export class ApiError extends Error {
  readonly status: number;
  readonly requestId: string | null;

  constructor(status: number, message: string, requestId: string | null) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.requestId = requestId;
  }
}

type ValidationItem = { loc?: (string | number)[]; msg?: string };

export function describeDetail(detail: unknown): string {
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail)) {
    return (detail as ValidationItem[])
      .map((d) => {
        const field = (d.loc ?? []).filter((p) => p !== "body" && p !== "query").join(".");
        const msg = (d.msg ?? "invalid value").replace(/^Value error, /, "");
        return field ? `${field}: ${msg}` : msg;
      })
      .join("; ");
  }
  return "Unexpected error";
}

export function toQuery(params: object): string {
  const q = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v === undefined || v === null || v === "") continue;
    if (Array.isArray(v)) v.forEach((item) => q.append(k, String(item)));
    else q.set(k, String(v));
  }
  const s = q.toString();
  return s ? `?${s}` : "";
}

export function createClient(baseUrl: string = import.meta.env.VITE_API_URL ?? "/api", fetchImpl: typeof fetch = fetch) {
  async function request<T>(path: string, init: RequestInit = {}): Promise<T> {
    let res: Response;
    try {
      res = await fetchImpl(`${baseUrl}${path}`, init);
    } catch (e) {
      if (e instanceof DOMException && e.name === "AbortError") throw e;
      throw new ApiError(0, "Can't reach the server. Check your connection and try again.", null);
    }
    const requestId = res.headers.get("X-Request-ID");
    if (!res.ok) {
      let detail: unknown = res.statusText;
      try {
        detail = ((await res.json()) as { detail?: unknown }).detail ?? detail;
      } catch {
        /* non-JSON error body */
      }
      const message = res.status >= 500 ? "Something went wrong on the server." : describeDetail(detail);
      throw new ApiError(res.status, message, requestId);
    }
    return (await res.json()) as T;
  }

  const get = <T,>(path: string, signal?: AbortSignal) => request<T>(path, { signal });

  return {
    health: (signal?: AbortSignal) => get<Health>("/health", signal),
    listPerfumes: (params: ListParams, signal?: AbortSignal) => get<PerfumePage>(`/perfumes${toQuery(params)}`, signal),
    search: (params: SearchParams, signal?: AbortSignal) => get<SearchResponse>(`/search${toQuery(params)}`, signal),
    match: (q: string, limit = 8, signal?: AbortSignal) =>
      get<MatchHit[]>(`/perfumes/match${toQuery({ q, limit })}`, signal),
    alternatives: (id: number, params: AlternativesParams = {}, signal?: AbortSignal) =>
      get<AlternativesResponse>(`/perfumes/${id}/alternatives${toQuery(params)}`, signal),
    predict: (smiles: string, signal?: AbortSignal) =>
      request<PredictResponse>("/predict", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ smiles }),
        signal,
      }),
    modelMetrics: (signal?: AbortSignal) => get<ModelMetrics>("/model/metrics", signal),
  };
}

export type ApiClient = ReturnType<typeof createClient>;
