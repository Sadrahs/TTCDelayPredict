import { useEffect, useState } from "react";
import { api } from "../api.js";
import { count, fullCount, minutes, percent, routeLabel, titleCase } from "../format.js";
import DelayMap from "./DelayMap.jsx";
import HotspotChart from "./HotspotChart.jsx";

const FILTERS = [
  { value: "all", label: "All modes" },
  { value: "bus", label: "Bus" },
  { value: "streetcar", label: "Streetcar" },
  { value: "subway", label: "Subway" },
];

const cause = (c) => c ?? "–";

export default function Hotspots({ routes }) {
  const [mode, setMode] = useState("all");
  const [data, setData] = useState({});
  const [error, setError] = useState(null);

  useEffect(() => {
    if (data[mode]) return;
    let cancelled = false;
    setError(null);
    Promise.all([api.hotspots(mode, 10), api.stations(mode)])
      .then(([spots, stations]) => {
        if (!cancelled) setData((d) => ({ ...d, [mode]: { spots, stations } }));
      })
      .catch((e) => !cancelled && setError(e.message));
    return () => { cancelled = true; };
  }, [mode, data]);

  const names = Object.fromEntries(routes.map((r) => [r.route_key, r.name]));
  const current = data[mode];
  const label = FILTERS.find((f) => f.value === mode).label;

  return (
    <div className="hotspots">
      <div className="filter-row">
        <fieldset className="segmented" aria-label="Mode">
          {FILTERS.map((f) => (
            <label key={f.value} className={mode === f.value ? "selected" : undefined}>
              <input type="radio" name="hotspot-mode" value={f.value}
                checked={mode === f.value} onChange={() => setMode(f.value)} />
              {f.label}
            </label>
          ))}
        </fieldset>
        {current && (
          <p className="muted">
            {current.spots.period_start} to {current.spots.period_end}, delays over 0 minutes
          </p>
        )}
      </div>

      {error && <p className="error" role="alert">{error}</p>}
      {!current && !error && <p className="muted">Loading…</p>}

      {current && (
        <>
          <div className="tiles">
            <div className="tile">
              <span className="tile-label">Delays recorded</span>
              <span className="tile-value">{count(current.spots.total_delays)}</span>
            </div>
            <div className="tile">
              <span className="tile-label">Hours of delay</span>
              <span className="tile-value">
                {count(Math.round(current.spots.total_delay_minutes / 60))}
              </span>
            </div>
            <div className="tile">
              <span className="tile-label">Top cause</span>
              <span className="tile-value">{cause(current.spots.causes[0]?.cause)}</span>
              {current.spots.causes[0] && (
                <span className="tile-note">{percent(current.spots.causes[0].share)} of delays</span>
              )}
            </div>
          </div>

          <DelayMap data={current.stations} modeLabel={mode === "all" ? "All" : label} />

          <div className="chart-grid">
            <HotspotChart
              title="Stations with the most delays"
              subtitle="Subway stations, and bus or streetcar delays logged at a station"
              columns={{ label: "Station" }}
              rows={current.spots.stations.map((s) => ({
                key: s.station, label: titleCase(s.station), value: s.delays,
                details: [["Total", `${fullCount(s.delay_minutes)} min`],
                  ["Median", minutes(s.median_minutes)], ["Top cause", cause(s.top_cause)]],
              }))}
            />
            <HotspotChart
              title="Routes with the most delays"
              subtitle="Bus and streetcar routes, and subway lines"
              columns={{ label: "Route" }}
              rows={current.spots.routes.map((r) => ({
                key: r.route_key,
                label: `${mode === "all" && r.mode !== "subway" ? `${r.mode[0].toUpperCase()}${r.mode.slice(1)} ` : ""}${routeLabel({ ...r, name: names[r.route_key] })}`,
                value: r.delays,
                details: [["Total", `${fullCount(r.delay_minutes)} min`],
                  ["Median", minutes(r.median_minutes)], ["Top cause", cause(r.top_cause)]],
              }))}
            />
            <HotspotChart
              title="Delay causes"
              subtitle="Share of all recorded delays"
              columns={{ label: "Cause" }}
              rows={current.spots.causes.map((c) => ({
                key: c.cause, label: c.cause, value: c.delays,
                details: [["Share", percent(c.share)], ["Total", `${fullCount(c.delay_minutes)} min`],
                  ["Median", minutes(c.median_minutes)]],
              }))}
            />
          </div>
        </>
      )}
    </div>
  );
}
