import { CircleMarker, MapContainer, Polyline, TileLayer, Tooltip } from "react-leaflet";
import "leaflet/dist/leaflet.css";
import { LINE_NAMES, fullCount, minutes, titleCase } from "../format.js";

const TORONTO = [43.705, -79.4];
const MAX_RADIUS = 22; // px, for the station with the most delays
const MIN_RADIUS = 3;
const CLOSED_LINES = new Set(["SRT"]);

// OpenStreetMap's standard tiles suit light use with attribution; a busy deployment should use
// its own tile provider (set VITE_TILE_URL). Dark mode dims the tiles with a CSS filter.
const TILES = import.meta.env.VITE_TILE_URL ?? "https://tile.openstreetmap.org/{z}/{x}/{y}.png";
const ATTRIBUTION =
  '&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors';

/** Circle area grows with the delay count. */
export function radius(delays, most) {
  if (!delays || !most) return MIN_RADIUS;
  return MIN_RADIUS + (MAX_RADIUS - MIN_RADIUS) * Math.sqrt(delays / most);
}

function SizeKey({ most }) {
  if (!most) return null;
  const steps = [most, most / 4, most / 16].map((v) => Math.round(v / 100) * 100 || Math.round(v));
  return (
    <div className="size-key" aria-hidden="true">
      {steps.map((v) => {
        const r = radius(v, most);
        return (
          <span key={v} className="size-step">
            <svg width={2 * MAX_RADIUS + 4} height={2 * r + 4}>
              <circle cx={MAX_RADIUS + 2} cy={r + 2} r={r} className="key-circle" />
            </svg>
            {fullCount(v)}
          </span>
        );
      })}
    </div>
  );
}

export default function DelayMap({ data, modeLabel }) {
  const byName = Object.fromEntries(data.stations.map((s) => [s.station, s]));
  const most = Math.max(0, ...data.stations.map((s) => s.delays));
  // Draw small circles last so big ones don't cover them.
  const stations = [...data.stations].sort((a, b) => b.delays - a.delays);

  return (
    <section className="panel map-panel" aria-labelledby="map-title">
      <header className="chart-head">
        <div>
          <h3 id="map-title">Delays by subway station</h3>
          <p className="muted">
            {modeLabel} delays recorded at each station, {data.period_start.slice(0, 4)}–
            {data.period_end.slice(0, 4)}. Circle area shows the count. Gray lines are the
            subway; dashed is Line 3, closed in 2023.
          </p>
        </div>
      </header>
      <div className="map-frame">
        <MapContainer center={TORONTO} zoom={11} minZoom={10} maxZoom={16} scrollWheelZoom={false}
          className="map" aria-label="Map of delays at subway stations">
          <TileLayer url={TILES} attribution={ATTRIBUTION} className="base-tiles" />
          {Object.entries(data.lines).map(([line, names]) => (
            <Polyline
              key={line}
              positions={names.filter((n) => byName[n]).map((n) => [byName[n].lat, byName[n].lon])}
              pathOptions={{
                className: "subway-line", weight: 3, opacity: 0.7,
                dashArray: CLOSED_LINES.has(line) ? "6 6" : undefined,
              }}
            />
          ))}
          {stations.map((s) => (
            <CircleMarker
              key={s.station}
              center={[s.lat, s.lon]}
              radius={radius(s.delays, most)}
              pathOptions={{ className: s.delays ? "station-mark" : "station-mark empty", weight: 2 }}
            >
              <Tooltip direction="top" offset={[0, -radius(s.delays, most)]}>
                <strong>{titleCase(s.station)}</strong>
                <br />
                {s.lines.map((l) => LINE_NAMES[l] ?? l).join(" · ")}
                <br />
                {fullCount(s.delays)} delays
                {s.delays > 0 && (
                  <>
                    , {fullCount(s.delay_minutes)} min total
                    <br />
                    Median {minutes(s.median_minutes)} · Most often {s.top_cause?.toLowerCase()}
                  </>
                )}
              </Tooltip>
            </CircleMarker>
          ))}
        </MapContainer>
      </div>
      <SizeKey most={most} />
    </section>
  );
}
