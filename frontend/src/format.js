// Display helpers shared by the components. Times are shown in Toronto time.

const TORONTO = "America/Toronto";

export const MODES = [
  { value: "bus", label: "Bus" },
  { value: "streetcar", label: "Streetcar" },
  { value: "subway", label: "Subway" },
];

export const LINE_NAMES = {
  YU: "Line 1 Yonge-University",
  BD: "Line 2 Bloor-Danforth",
  SRT: "Line 3 Scarborough (closed 2023)",
  SHP: "Line 4 Sheppard",
};

/** "BLOOR-YONGE" -> "Bloor-Yonge", "ST CLAIR WEST" -> "St Clair West", "VAUGHAN MC" -> "Vaughan MC" */
export function titleCase(text) {
  return text
    .toLowerCase()
    .replace(/(^|[\s\-/(])([a-z])/g, (_, sep, ch) => sep + ch.toUpperCase())
    .replace(/\bMc\b/g, "MC")
    .replace(/'S\b/g, "'s");
}

export function routeLabel({ mode, route, name }) {
  if (mode === "subway") return LINE_NAMES[route] ?? route;
  return name ? `${route} ${name}` : route;
}

/** 0.1929 -> "19%"; small values keep a decimal so they don't read as zero. */
export function percent(p) {
  const value = p * 100;
  if (value > 0 && value < 1) return `${value.toFixed(1)}%`;
  return `${Math.round(value)}%`;
}

const compact = new Intl.NumberFormat("en-CA", { notation: "compact", maximumFractionDigits: 1 });
const whole = new Intl.NumberFormat("en-CA");

/** Full under 10,000, compact above: 9,876 / 12.9K / 4.5M. */
export function count(n) {
  return n < 10_000 ? whole.format(n) : compact.format(n);
}

export function fullCount(n) {
  return whole.format(n);
}

/** Minutes, rounded to whole minutes (at least 1 when positive). */
export function minutes(m) {
  if (m == null) return "–";
  const rounded = Math.max(Math.round(m), m > 0 ? 1 : 0);
  return `${rounded} min`;
}

/** How the prediction compares with the route's usual rate at that hour. */
export function comparison(probability, usual) {
  if (usual <= 0) return probability > 0 ? "Usually no delays at this hour" : "Same as usual";
  const ratio = probability / usual;
  if (ratio >= 1.15) return `${ratio.toFixed(1)}× the usual rate`;
  if (ratio <= 0.87) return "Lower than usual";
  return "About the usual rate";
}

/** "Wed, Jan 15, 8–9 a.m." for the clock hour starting at an ISO time with offset. */
export function hourRange(isoStart) {
  const start = new Date(isoStart);
  const end = new Date(start.getTime() + 3_600_000);
  const day = start.toLocaleDateString("en-CA", {
    timeZone: TORONTO, weekday: "short", month: "short", day: "numeric", year: "numeric",
  });
  const time = (d) =>
    d.toLocaleTimeString("en-CA", { timeZone: TORONTO, hour: "numeric", minute: "2-digit" });
  return `${day}, ${time(start)} to ${time(end)}`;
}

/** Value for <input type="datetime-local">: the current Toronto time, to the minute. */
export function torontoNow(now = new Date()) {
  const parts = Object.fromEntries(
    new Intl.DateTimeFormat("en-CA", {
      timeZone: TORONTO, year: "numeric", month: "2-digit", day: "2-digit",
      hour: "2-digit", minute: "2-digit", hourCycle: "h23",
    })
      .formatToParts(now)
      .map((p) => [p.type, p.value]),
  );
  return `${parts.year}-${parts.month}-${parts.day}T${parts.hour}:${parts.minute}`;
}

export const WEATHER_LABELS = {
  temp_c: "Temperature",
  wind_speed_kmh: "Wind",
  visibility_km: "Visibility",
};

export function weatherValue(name, value) {
  if (name === "temp_c") return `${value.toFixed(1)} °C`;
  if (name === "wind_speed_kmh") return `${Math.round(value)} km/h`;
  if (name === "visibility_km") return `${value.toFixed(1)} km`;
  return String(value);
}
