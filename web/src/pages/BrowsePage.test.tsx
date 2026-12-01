import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import { ApiProvider } from "../api/ApiProvider";
import type { ApiClient, PerfumePage } from "../api/client";
import { aventus } from "../test/fixtures";
import { BrowsePage } from "./BrowsePage";

const page = (n: number, pages = 3): PerfumePage => ({
  items: [{ ...aventus, id: n, name: `Perfume ${n}` }],
  total: 60,
  page: n,
  page_size: 20,
  pages,
});

function renderWith(listPerfumes: ApiClient["listPerfumes"]) {
  return render(
    <ApiProvider client={{ listPerfumes } as unknown as ApiClient}>
      <BrowsePage />
    </ApiProvider>,
  );
}

describe("BrowsePage", () => {
  it("lists perfumes and pages through them", async () => {
    const list = vi.fn(async (p: { page?: number }) => page(p.page ?? 1));
    renderWith(list as unknown as ApiClient["listPerfumes"]);
    expect(await screen.findByRole("link", { name: "Perfume 1" })).toBeInTheDocument();
    expect(screen.getByText(/60 perfumes · page 1 of 3/)).toBeInTheDocument();
    expect(screen.getByRole("button", { name: "Previous" })).toBeDisabled();
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    expect(await screen.findByRole("link", { name: "Perfume 2" })).toBeInTheDocument();
    expect(list).toHaveBeenLastCalledWith(expect.objectContaining({ page: 2, sort: "most_rated" }), expect.any(AbortSignal));
  });

  it("sends filters and goes back to page 1 when they change", async () => {
    const list = vi.fn(async (p: { page?: number }) => page(p.page ?? 1));
    renderWith(list as unknown as ApiClient["listPerfumes"]);
    await screen.findByRole("link", { name: "Perfume 1" });
    await userEvent.click(screen.getByRole("button", { name: "Next" }));
    await screen.findByRole("link", { name: "Perfume 2" });
    await userEvent.selectOptions(screen.getByLabelText("For"), "women");
    await userEvent.type(screen.getByLabelText("Contains note"), "oud");
    await userEvent.selectOptions(screen.getByLabelText("Price tier"), "Budget");
    await vi.waitFor(() =>
      expect(list).toHaveBeenLastCalledWith(
        expect.objectContaining({ audience: "women", note: "oud", tier: ["Budget"], page: 1 }),
        expect.any(AbortSignal),
      ),
    );
  });

  it("says so when nothing matches", async () => {
    renderWith(vi.fn().mockResolvedValue({ items: [], total: 0, page: 1, page_size: 20, pages: 1 }));
    expect(await screen.findByText(/Nothing matches those filters/)).toBeInTheDocument();
  });
});
