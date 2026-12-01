import { render, screen } from "@testing-library/react";
import { MemoryRouter } from "react-router-dom";
import { describe, expect, it, vi } from "vitest";
import { ApiProvider } from "./api/ApiProvider";
import type { ApiClient } from "./api/client";
import { App } from "./App";

describe("App", () => {
  it("routes to the predictor page and marks the active link", () => {
    const client = { modelMetrics: vi.fn(() => new Promise(() => {})) } as unknown as ApiClient;
    render(
      <ApiProvider client={client}>
        <MemoryRouter initialEntries={["/predict"]}>
          <App />
        </MemoryRouter>
      </ApiProvider>,
    );
    expect(screen.getByRole("heading", { name: "Predict an odor from structure" })).toBeInTheDocument();
    expect(screen.getByRole("link", { name: "Odor predictor" })).toHaveClass("active");
  });

  it("shows not found for unknown paths", () => {
    render(
      <ApiProvider client={{} as ApiClient}>
        <MemoryRouter initialEntries={["/nope"]}>
          <App />
        </MemoryRouter>
      </ApiProvider>,
    );
    expect(screen.getByText("Page not found.")).toBeInTheDocument();
  });
});
