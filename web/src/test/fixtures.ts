import type { Perfume, PredictResponse, SearchResponse } from "../api/client";

export const aventus: Perfume = {
  id: 1,
  name: "Aventus",
  slug: "aventus",
  brand: "Creed",
  brand_slug: "creed",
  url: "https://www.fragrantica.com/perfume/Creed/Aventus-9828.html",
  gender: "men",
  rating_value: 4.34,
  rating_count: 19581,
  year: 2010,
  notes: { top: ["bergamot", "pineapple"], middle: ["birch", "patchouli"], base: ["musk", "oak moss"] },
  accords: ["fruity", "leather"],
  price: { usd_per_100ml: 450, tier: "Luxury niche" },
};

export const searchResponse: SearchResponse = {
  query: "pineapple birch",
  results: [
    { perfume: aventus, score: 0.41 },
    { perfume: { ...aventus, id: 2, name: "Club De Nuit Intense Man", brand: "Armaf", brand_slug: "armaf" }, score: 0.38 },
  ],
};

export const vanillin: PredictResponse = {
  smiles: "COc1cc(C=O)ccc1O",
  top_descriptors: ["vanilla", "sweet", "phenolic"],
  known_descriptors: ["vanilla", "sweet", "creamy"],
  descriptors: [
    { descriptor: "vanilla", probability: 0.92, typical: 0.03 },
    { descriptor: "sweet", probability: 0.84, typical: 0.29 },
    { descriptor: "phenolic", probability: 0.53, typical: 0.04 },
  ],
};

export function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });
}
