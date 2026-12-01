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
      n_molecules: 93, cv_accuracy: 0.6344, chance_accuracy: 0.0909, trained_at: "2026-11-25", artifact: { sha256: "60748720aa746389" },
    }),
  } as unknown as ApiClient;
  return render(
    <ApiProvider client={client}>
      <PredictPage />
    </ApiProvider>,
  );
}

describe("PredictPage", () => {
  it("shows the predicted family and probabilities", async () => {
    const predict = vi.fn().mockResolvedValue(vanillin);
    renderWith(predict);
    await userEvent.click(screen.getByRole("button", { name: "Predict" }));
    expect(await screen.findByText("sweet", { selector: ".verdict" })).toBeInTheDocument();
    expect(screen.getByText(/This is Vanillin/)).toBeInTheDocument();
    expect(screen.getByText("83%")).toBeInTheDocument();
    expect(await screen.findByText(/63% cross-validated accuracy/)).toBeInTheDocument();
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
