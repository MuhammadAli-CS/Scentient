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
  family: "sweet",
  in_training_set: "Vanillin",
  probabilities: [
    { family: "sweet", probability: 0.83 },
    { family: "woody", probability: 0.04 },
  ],
};

export function jsonResponse(body: unknown, status = 200, headers: Record<string, string> = {}): Response {
  return new Response(JSON.stringify(body), { status, headers: { "Content-Type": "application/json", ...headers } });
}
