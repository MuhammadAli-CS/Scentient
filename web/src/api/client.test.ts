import { describe, expect, it, vi } from "vitest";
import { jsonResponse, searchResponse, vanillin } from "../test/fixtures";
import { ApiError, createClient, describeDetail, toQuery } from "./client";

function clientWith(response: (() => Response) | Response | Error) {
  const fetchImpl = vi.fn(async () => {
    if (response instanceof Error) throw response;
    return typeof response === "function" ? response() : response;
  });
  return { api: createClient("/api", fetchImpl as unknown as typeof fetch), fetchImpl };
}

describe("toQuery", () => {
  it("drops empty values and encodes the rest", () => {
    expect(toQuery({ note: "ylang ylang", house: "", audience: undefined, page: 2, clones_only: false })).toBe(
      "?note=ylang+ylang&page=2&clones_only=false",
    );
    expect(toQuery({})).toBe("");
  });
});

describe("describeDetail", () => {
  it("turns FastAPI validation errors into one sentence", () => {
    const detail = [{ loc: ["body", "smiles"], msg: "Value error, not a valid SMILES string", type: "value_error" }];
    expect(describeDetail(detail)).toBe("smiles: not a valid SMILES string");
  });
  it("passes plain strings through", () => {
    expect(describeDetail("perfume not found")).toBe("perfume not found");
  });
});

describe("createClient", () => {
  it("calls the search endpoint with typed params and returns the body", async () => {
    const { api, fetchImpl } = clientWith(jsonResponse(searchResponse));
    const res = await api.search({ notes: "pineapple birch", limit: 5 });
    expect(fetchImpl).toHaveBeenCalledWith("/api/search?notes=pineapple+birch&limit=5", expect.anything());
    expect(res.results).toHaveLength(2);
  });

  it("POSTs JSON to /predict", async () => {
    const { api, fetchImpl } = clientWith(jsonResponse(vanillin));
    await expect(api.predict("COc1cc(C=O)ccc1O")).resolves.toMatchObject({ top_descriptors: ["vanilla", "sweet", "phenolic"] });
    const [url, init] = fetchImpl.mock.calls[0] as unknown as [string, RequestInit];
    expect(url).toBe("/api/predict");
    expect(init.method).toBe("POST");
    expect(JSON.parse(init.body as string)).toEqual({ smiles: "COc1cc(C=O)ccc1O" });
  });

  it("raises ApiError with the validation message and request id on 422", async () => {
    const detail = [{ loc: ["body", "smiles"], msg: "Value error, not a valid SMILES string" }];
    const { api } = clientWith(jsonResponse({ detail }, 422, { "X-Request-ID": "req-1" }));
    const err = await api.predict("((").catch((e: unknown) => e);
    expect(err).toBeInstanceOf(ApiError);
    expect(err).toMatchObject({ status: 422, message: "smiles: not a valid SMILES string", requestId: "req-1" });
  });

  it("hides server internals on 500", async () => {
    const { api } = clientWith(jsonResponse({ detail: "internal error" }, 500));
    await expect(api.health()).rejects.toMatchObject({ status: 500, message: "Something went wrong on the server." });
  });

  it("reports network failures as status 0", async () => {
    const { api } = clientWith(new TypeError("Failed to fetch"));
    await expect(api.modelMetrics()).rejects.toMatchObject({ status: 0 });
  });

  it("builds alternatives and match URLs", async () => {
    const { api, fetchImpl } = clientWith(() => jsonResponse([]));
    await api.match("dior savage", 3);
    expect(fetchImpl).toHaveBeenLastCalledWith("/api/perfumes/match?q=dior+savage&limit=3", expect.anything());
    await api.alternatives(42, { clones_only: true, limit: 5 });
    expect(fetchImpl).toHaveBeenLastCalledWith("/api/perfumes/42/alternatives?clones_only=true&limit=5", expect.anything());
    await api.listPerfumes({ note: "oud", page: 1, tier: ["Budget", "Niche"] });
    expect(fetchImpl).toHaveBeenLastCalledWith("/api/perfumes?note=oud&page=1&tier=Budget&tier=Niche", expect.anything());
  });
});
