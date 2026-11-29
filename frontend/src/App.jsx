import { useEffect, useState } from "react";
import { api } from "./api.js";
import Hotspots from "./components/Hotspots.jsx";
import PredictForm from "./components/PredictForm.jsx";
import ResultCard from "./components/ResultCard.jsx";

const VIEWS = [
  { hash: "#/", label: "Trip check" },
  { hash: "#/hotspots", label: "Hotspots" },
];

function useHash() {
  const [hash, setHash] = useState(() => window.location.hash || "#/");
  useEffect(() => {
    const update = () => setHash(window.location.hash || "#/");
    window.addEventListener("hashchange", update);
    return () => window.removeEventListener("hashchange", update);
  }, []);
  return hash;
}

export default function App() {
  const hash = useHash();
  const [routes, setRoutes] = useState(null);
  const [stations, setStations] = useState([]);
  const [loadError, setLoadError] = useState(null);
  const [prediction, setPrediction] = useState(null);
  const [predictError, setPredictError] = useState(null);
  const [busy, setBusy] = useState(false);

  useEffect(() => {
    Promise.all([api.routes(), api.stations()])
      .then(([r, s]) => { setRoutes(r.routes); setStations(s.stations); })
      .catch((e) => setLoadError(e.message));
  }, []);

  async function predict(body, context) {
    setBusy(true);
    setPredictError(null);
    try {
      setPrediction({ result: await api.predict(body), ...context });
    } catch (e) {
      setPredictError(e.message);
    } finally {
      setBusy(false);
    }
  }

  const view = hash.startsWith("#/hotspots") ? "hotspots" : "trip";

  return (
    <div className="app">
      <header className="masthead">
        <div>
          <h1>TTC Delay Predictor</h1>
          <p className="muted">
            Delay risk for Toronto buses, streetcars, and subways, learned from 2022–2024 TTC
            delay logs and Pearson weather.
          </p>
        </div>
        <nav aria-label="Views">
          {VIEWS.map((v) => (
            <a key={v.hash} href={v.hash}
              aria-current={(v.hash === "#/hotspots") === (view === "hotspots") ? "page" : undefined}>
              {v.label}
            </a>
          ))}
        </nav>
      </header>

      <main>
        {loadError && (
          <p className="error" role="alert">
            {loadError} Start it from the repository root with{" "}
            <code>uvicorn src.api.main:app</code>.
          </p>
        )}
        {!loadError && !routes && <p className="muted">Loading routes…</p>}
        {routes && view === "trip" && (
          <div className="trip">
            <PredictForm routes={routes} stations={stations} busy={busy} onSubmit={predict} />
            <div>
              {predictError && <p className="error" role="alert">{predictError}</p>}
              {prediction ? (
                <ResultCard {...prediction} />
              ) : (
                <section className="panel placeholder">
                  <h2>How it works</h2>
                  <p>
                    Pick a route and a time. The model estimates the chance of at least one
                    recorded delay on that route during that clock hour, and how long a delay
                    usually lasts.
                  </p>
                  <p className="muted">
                    Predictions cover routes running at the end of 2024. Recent delay rates come
                    from the last 28 days of published data, so they lag the present.
                  </p>
                </section>
              )}
            </div>
          </div>
        )}
        {routes && view === "hotspots" && <Hotspots routes={routes} />}
      </main>

      <footer className="muted">
        Data: Toronto Open Data (TTC delay logs, GTFS) and Environment and Climate Change Canada.
        Not affiliated with the TTC.
      </footer>
    </div>
  );
}
