import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiProvider } from "../api/ApiProvider";
import type { AlternativesResponse, ApiClient } from "../api/client";
import { aventus } from "../test/fixtures";
import { AlternativesPage } from "./AlternativesPage";

const cdnim = { ...aventus, id: 2, name: "Club De Nuit Intense Man", brand: "Armaf", brand_slug: "armaf" };
const response: AlternativesResponse = {
  base: aventus,
  results: [
    { perfume: { ...cdnim, price: { usd_per_100ml: 40, tier: "Budget" } }, similarity: 46.4, shared_notes: ["bergamot", "birch"], saving_usd: 410 },
  ],
};

function renderWith(overrides: Partial<ApiClient> = {}) {
  const client = {
    match: vi.fn().mockResolvedValue([
      { id: 1, label: "Aventus by Creed (2010, men)", score: 100 },
      { id: 7, label: "Aventus Cologne by Creed (2019, men)", score: 90 },
    ]),
    alternatives: vi.fn().mockResolvedValue(response),
    ...overrides,
  } as unknown as ApiClient;
  render(
    <ApiProvider client={client}>
      <AlternativesPage />
    </ApiProvider>,
  );
  return client;
}

describe("AlternativesPage", () => {
  it("resolves the name, then shows alternatives with their match score", async () => {
    const client = renderWith();
    expect(await screen.findByRole("link", { name: "Club De Nuit Intense Man" })).toBeInTheDocument();
    expect(screen.getByText("46% match")).toBeInTheDocument();
    expect(screen.getByText("about $410 less")).toBeInTheDocument();
    expect(client.alternatives).toHaveBeenCalledWith(1, expect.objectContaining({ hide_same_house: true }), expect.any(AbortSignal));
  });

  it("sends the price filters", async () => {
    const client = renderWith();
    await screen.findByRole("link", { name: "Club De Nuit Intense Man" });
    await userEvent.click(screen.getByLabelText("Cheaper than the original"));
    await userEvent.selectOptions(screen.getByLabelText("Max price per 100 ml"), "50");
    await vi.waitFor(() =>
      expect(client.alternatives).toHaveBeenLastCalledWith(
        1,
        expect.objectContaining({ cheaper_only: true, max_price: 50 }),
        expect.any(AbortSignal),
      ),
    );
  });

  it("refetches for another catalogue entry and for the clone filter", async () => {
    const client = renderWith();
    await screen.findByRole("link", { name: "Club De Nuit Intense Man" });
    await userEvent.selectOptions(screen.getByLabelText("Closest catalogue entries"), "7");
    await vi.waitFor(() => expect(client.alternatives).toHaveBeenLastCalledWith(7, expect.anything(), expect.any(AbortSignal)));
    await userEvent.click(screen.getByLabelText("Clone houses only"));
    await vi.waitFor(() =>
      expect(client.alternatives).toHaveBeenLastCalledWith(7, expect.objectContaining({ clones_only: true }), expect.any(AbortSignal)),
    );
  });
});
