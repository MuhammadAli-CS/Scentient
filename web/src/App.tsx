import { NavLink, Route, Routes } from "react-router-dom";
import { AlternativesPage } from "./pages/AlternativesPage";
import { BrowsePage } from "./pages/BrowsePage";
import { PredictPage } from "./pages/PredictPage";
import { SearchPage } from "./pages/SearchPage";

const LINKS = [
  ["/", "Browse"],
  ["/search", "Search"],
  ["/alternatives", "Alternatives"],
  ["/predict", "Odor predictor"],
] as const;

export function App() {
  return (
    <>
      <nav className="nav">
        <span className="brand">Scentient</span>
        {LINKS.map(([to, label]) => (
          <NavLink key={to} to={to} end={to === "/"}>
            {label}
          </NavLink>
        ))}
      </nav>
      <main>
        <Routes>
          <Route path="/" element={<BrowsePage />} />
          <Route path="/search" element={<SearchPage />} />
          <Route path="/alternatives" element={<AlternativesPage />} />
          <Route path="/predict" element={<PredictPage />} />
          <Route path="*" element={<p className="status">Page not found.</p>} />
        </Routes>
      </main>
    </>
  );
}
