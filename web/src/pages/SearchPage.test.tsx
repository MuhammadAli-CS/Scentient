import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiProvider } from "../api/ApiProvider";
import { ApiError, type ApiClient } from "../api/client";
import { searchResponse } from "../test/fixtures";
import { SearchPage } from "./SearchPage";

function renderWith(search: ApiClient["search"]) {
  const client = { search } as unknown as ApiClient;
  return render(
    <ApiProvider client={client}>
      <SearchPage />
    </ApiProvider>,
  );
}

describe("SearchPage", () => {
  it("shows a loading state, then ranked results with scores", async () => {
    const search = vi.fn().mockResolvedValue(searchResponse);
    renderWith(search);
    expect(await screen.findByRole("status")).toHaveTextContent("Searching");
    expect(await screen.findByRole("link", { name: "Aventus" })).toBeInTheDocument();
    expect(screen.getByText("0.41")).toBeInTheDocument();
    expect(screen.getByText(/Top 2 matches/)).toBeInTheDocument();
    expect(search).toHaveBeenCalledWith(expect.objectContaining({ notes: "vanilla tonka caramel coffee" }), expect.any(AbortSignal));
  });

  it("searches again when an example is picked", async () => {
    const search = vi.fn().mockResolvedValue(searchResponse);
    renderWith(search);
    await screen.findByRole("link", { name: "Aventus" });
    await userEvent.click(screen.getByRole("button", { name: "Smoky leather" }));
    await vi.waitFor(() =>
      expect(search).toHaveBeenLastCalledWith(expect.objectContaining({ notes: "leather smoke birch tobacco" }), expect.any(AbortSignal)),
    );
  });

  it("shows the error message and request id when the API fails", async () => {
    renderWith(vi.fn().mockRejectedValue(new ApiError(500, "Something went wrong on the server.", "abc123")));
    const alert = await screen.findByRole("alert");
    expect(alert).toHaveTextContent("Something went wrong on the server.");
    expect(alert).toHaveTextContent("abc123");
  });

  it("explains an empty result", async () => {
    renderWith(vi.fn().mockResolvedValue({ query: "zzz", results: [] }));
    expect(await screen.findByText(/None of those words appear/)).toBeInTheDocument();
  });
});
