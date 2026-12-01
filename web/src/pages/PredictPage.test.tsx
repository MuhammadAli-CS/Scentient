import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiProvider } from "../api/ApiProvider";
import { ApiError, type ApiClient } from "../api/client";
import { vanillin } from "../test/fixtures";
import { PredictPage } from "./PredictPage";

function renderWith(predict: ApiClient["predict"]) {
  const client = {
    predict,
    modelMetrics: vi.fn().mockResolvedValue({
      n_molecules: 4983, top3_hit_rate: 0.8832, top3_hit_rate_baseline: 0.6336, trained_at: "2026-11-29", artifact: { sha256: "abc" },
    }),
  } as unknown as ApiClient;
  return render(
    <ApiProvider client={client}>
      <PredictPage />
    </ApiProvider>,
  );
}

describe("PredictPage", () => {
  it("shows the top descriptors, their probabilities and the training labels", async () => {
    const predict = vi.fn().mockResolvedValue(vanillin);
    renderWith(predict);
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));
    expect(await screen.findByText("vanilla, sweet, phenolic", { selector: ".verdict" })).toBeInTheDocument();
    expect(screen.getByText(/in the training data, described as: vanilla, sweet, creamy/)).toBeInTheDocument();
    expect(screen.getByText("92%")).toBeInTheDocument();
    expect(await screen.findByText(/learned from 4,983 odorants; for 88%/)).toBeInTheDocument();
  });

  it("shows the API's message for an invalid SMILES", async () => {
    const predict = vi.fn().mockRejectedValue(new ApiError(422, "smiles: not a valid SMILES string", "r1"));
    renderWith(predict);
    const input = screen.getByLabelText("SMILES");
    await userEvent.clear(input);
    await userEvent.type(input, "C1CC");
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));
    expect(await screen.findByRole("alert")).toHaveTextContent("not a valid SMILES string");
    expect(predict).toHaveBeenCalledWith("C1CC");
  });

  it("runs an example immediately", async () => {
    const predict = vi.fn().mockResolvedValue(vanillin);
    renderWith(predict);
    await userEvent.click(screen.getByRole("button", { name: "Limonene" }));
    expect(predict).toHaveBeenCalledWith("CC1=CCC(CC1)C(=C)C");
  });
});
