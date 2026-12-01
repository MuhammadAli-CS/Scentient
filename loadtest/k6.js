// Closed-loop load test of one SCENTIENT endpoint: VUS concurrent users, no think time.
//   ENDPOINT=search|alternatives|predict  VUS=20  DURATION=60s  BASE_URL=http://localhost:8000
import http from "k6/http";
import { check } from "k6";

const BASE = __ENV.BASE_URL || "http://localhost:8000";
const ENDPOINT = __ENV.ENDPOINT || "search";

// 40 realistic note queries; each user picks one at random per request.
const QUERIES = [
  "vanilla tonka", "oud rose", "bergamot neroli", "leather tobacco", "iris powdery", "fig green", "incense myrrh",
  "coffee caramel", "lavender tonka", "vetiver grapefruit", "saffron amber", "cherry almond", "jasmine tuberose",
  "sea salt", "pink pepper", "patchouli chocolate", "cedar sandalwood", "mango coconut", "honey tobacco", "violet leather",
  "lemon mint", "black pepper cardamom", "musk ambrette", "rum vanilla", "pear freesia", "birch smoke", "orange blossom",
  "cinnamon clove", "green tea", "lily of the valley", "pineapple birch", "rose pepper", "tea fig", "coconut vanilla",
  "osmanthus leather", "plum rose", "ginger citrus", "aldehydes iris", "pistachio", "praline",
];
const SMILES = [
  "COc1cc(C=O)ccc1O", "CC1=CCC(CC1)C(=C)C", "CC(C)C1CCC(C)CC1O", "OCCc1ccccc1", "CC1=CCC2CC1C2(C)C",
  "CCOC(=O)/C=C/c1ccccc1", "CC(C)=CCC/C(C)=C/COC=O", "O=C1C=Cc2ccccc2O1", "CC(=O)OCc1ccccc1", "CCCCCC1C(CC(=O)OC)CCC1=O",
  "CC(C)=CCCC(C)(O)C=C", "COc1cc(CC=C)ccc1O", "O=C/C=C/c1ccccc1", "CCCCCCCC=O", "CC1(C)CCCC2(C)C1CCC1(C)OCCC12",
  "CC(C)CCOC(C)=O", "CC/C=C\\CCO", "c1ccc2[nH]ccc2c1", "CC1CCCCCCCCCCCCC(=O)C1", "CC(=O)CCc1ccc(O)cc1",
];

export const options = {
  scenarios: {
    load: { executor: "constant-vus", vus: Number(__ENV.VUS || 20), duration: __ENV.DURATION || "60s" },
  },
  summaryTrendStats: ["avg", "min", "med", "p(90)", "p(95)", "p(99)", "max"],
  thresholds: { http_req_failed: ["rate<0.01"] },
};

const pick = (arr) => arr[Math.floor(Math.random() * arr.length)];

export function setup() {
  if (ENDPOINT !== "alternatives") return {};
  // The 200 most-rated perfumes: the ones people actually look up.
  const ids = [];
  for (const page of [1, 2]) {
    const res = http.get(`${BASE}/perfumes?page_size=100&page=${page}`);
    ids.push(...res.json("items").map((p) => p.id));
  }
  return { ids };
}

export default function (data) {
  let res;
  if (ENDPOINT === "search") {
    res = http.get(`${BASE}/search?notes=${encodeURIComponent(pick(QUERIES))}&limit=20`, { tags: { endpoint: "search" } });
  } else if (ENDPOINT === "alternatives") {
    res = http.get(`${BASE}/perfumes/${pick(data.ids)}/alternatives?limit=12`, { tags: { endpoint: "alternatives" } });
  } else if (ENDPOINT === "predict") {
    res = http.post(`${BASE}/predict`, JSON.stringify({ smiles: pick(SMILES) }), {
      headers: { "Content-Type": "application/json" },
      tags: { endpoint: "predict" },
    });
  } else {
    throw new Error(`unknown ENDPOINT ${ENDPOINT}`);
  }
  check(res, { "status 200": (r) => r.status === 200 });
}
