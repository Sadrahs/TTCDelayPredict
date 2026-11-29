import { useId, useMemo, useState } from "react";
import { LINE_NAMES, MODES, routeLabel, titleCase, torontoNow } from "../format.js";

const EMPTY_WEATHER = {
  temp_c: "", rain: false, snow: false, freezing: false,
  day_rain_mm: "", day_snow_cm: "", prev_day_snow_cm: "",
};

/** Request body for POST /predict. Blank weather fields are left out so the API uses typical
 *  values (temperature) or none (precipitation). */
export function buildRequest({ mode, route, datetime, weather }) {
  const w = {};
  if (weather.temp_c !== "") w.temp_c = Number(weather.temp_c);
  for (const flag of ["rain", "snow", "freezing"]) if (weather[flag]) w[flag] = true;
  for (const total of ["day_rain_mm", "day_snow_cm", "prev_day_snow_cm"]) {
    if (weather[total] !== "") w[total] = Number(weather[total]);
  }
  return { mode, route, datetime, weather: w };
}

/** Subway stations that a modeled line serves, with those lines. */
export function stationChoices(stations, routes) {
  const modeled = new Set(routes.filter((r) => r.mode === "subway").map((r) => r.route));
  return stations
    .map((s) => ({ ...s, lines: s.lines.filter((line) => modeled.has(line)) }))
    .filter((s) => s.lines.length)
    .sort((a, b) => a.station.localeCompare(b.station));
}

export default function PredictForm({ routes, stations, busy, onSubmit }) {
  const id = useId();
  const [mode, setMode] = useState("streetcar");
  const [routeByMode, setRouteByMode] = useState({});
  const [station, setStation] = useState("");
  const [line, setLine] = useState("");
  const [datetime, setDatetime] = useState(() => torontoNow());
  const [weather, setWeather] = useState(EMPTY_WEATHER);

  const modeRoutes = useMemo(
    () =>
      routes
        .filter((r) => r.mode === mode)
        .sort((a, b) => a.route.localeCompare(b.route, "en", { numeric: true })),
    [routes, mode],
  );
  const subwayStations = useMemo(() => stationChoices(stations, routes), [stations, routes]);
  const chosenStation = subwayStations.find((s) => s.station === station);
  const stationLines = chosenStation?.lines ?? [];

  const route =
    mode === "subway"
      ? stationLines.includes(line) ? line : stationLines[0] ?? ""
      : routeByMode[mode] ?? "";
  const ready = Boolean(route && datetime);

  const setField = (name) => (event) => {
    const { type, checked, value } = event.target;
    setWeather((w) => ({ ...w, [name]: type === "checkbox" ? checked : value }));
  };

  function submit(event) {
    event.preventDefault();
    if (!ready) return;
    const selected = routes.find((r) => r.mode === mode && r.route === route);
    onSubmit(buildRequest({ mode, route, datetime, weather }), {
      label: selected ? routeLabel(selected) : route,
      station: mode === "subway" ? chosenStation?.station : undefined,
    });
  }

  return (
    <form className="panel predict-form" onSubmit={submit} aria-labelledby={`${id}-title`}>
      <h2 id={`${id}-title`}>Check a trip</h2>

      <fieldset className="segmented" aria-label="Mode">
        {MODES.map((m) => (
          <label key={m.value} className={mode === m.value ? "selected" : undefined}>
            <input
              type="radio" name={`${id}-mode`} value={m.value}
              checked={mode === m.value} onChange={() => setMode(m.value)}
            />
            {m.label}
          </label>
        ))}
      </fieldset>

      {mode === "subway" ? (
        <div className="field-row">
          <label className="field">
            <span>Station</span>
            <select value={station} onChange={(e) => setStation(e.target.value)} required>
              <option value="">Choose a station</option>
              {subwayStations.map((s) => (
                <option key={s.station} value={s.station}>{titleCase(s.station)}</option>
              ))}
            </select>
          </label>
          {stationLines.length > 1 && (
            <label className="field">
              <span>Line</span>
              <select value={route} onChange={(e) => setLine(e.target.value)}>
                {stationLines.map((l) => (
                  <option key={l} value={l}>{LINE_NAMES[l] ?? l}</option>
                ))}
              </select>
            </label>
          )}
        </div>
      ) : (
        <label className="field">
          <span>Route</span>
          <select
            value={route}
            onChange={(e) => setRouteByMode((r) => ({ ...r, [mode]: e.target.value }))}
            required
          >
            <option value="">Choose a {mode} route</option>
            {modeRoutes.map((r) => (
              <option key={r.route_key} value={r.route}>{routeLabel(r)}</option>
            ))}
          </select>
        </label>
      )}
      {mode === "subway" && (
        <p className="hint">Delays are predicted for the whole line, not the station alone.</p>
      )}

      <label className="field">
        <span>Date and time (Toronto)</span>
        <input
          type="datetime-local" value={datetime} required
          onChange={(e) => setDatetime(e.target.value)}
        />
      </label>

      <details className="weather">
        <summary>Weather (optional)</summary>
        <p className="hint">
          Leave blank for a typical day: the usual temperature for that month and hour, and no
          rain or snow.
        </p>
        <label className="field">
          <span>Temperature (°C)</span>
          <input
            type="number" inputMode="decimal" min="-50" max="50" step="0.5"
            value={weather.temp_c} onChange={setField("temp_c")} placeholder="Typical"
          />
        </label>
        <fieldset className="checks">
          <legend>Falling during the hour</legend>
          <label><input type="checkbox" checked={weather.rain} onChange={setField("rain")} /> Rain</label>
          <label><input type="checkbox" checked={weather.snow} onChange={setField("snow")} /> Snow</label>
          <label>
            <input type="checkbox" checked={weather.freezing} onChange={setField("freezing")} /> Freezing rain
          </label>
        </fieldset>
        <div className="field-row three">
          <label className="field">
            <span>Snow today (cm)</span>
            <input type="number" min="0" max="200" step="0.5" value={weather.day_snow_cm}
              onChange={setField("day_snow_cm")} placeholder="0" />
          </label>
          <label className="field">
            <span>Rain today (mm)</span>
            <input type="number" min="0" max="300" step="0.5" value={weather.day_rain_mm}
              onChange={setField("day_rain_mm")} placeholder="0" />
          </label>
          <label className="field">
            <span>Snow yesterday (cm)</span>
            <input type="number" min="0" max="200" step="0.5" value={weather.prev_day_snow_cm}
              onChange={setField("prev_day_snow_cm")} placeholder="0" />
          </label>
        </div>
      </details>

      <button type="submit" className="primary" disabled={!ready || busy}>
        {busy ? "Checking…" : "Check delay risk"}
      </button>
    </form>
  );
}
