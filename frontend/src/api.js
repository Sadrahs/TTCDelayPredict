// Client for the FastAPI prediction service (src/api/main.py).

const BASE = (import.meta.env.VITE_API_URL ?? "/api").replace(/\/$/, "");

export class ApiError extends Error {
  constructor(message, status) {
    super(message);
    this.status = status;
  }
}

/** FastAPI error bodies: {detail: "text"} or {detail: [{loc, msg}, ...]} for validation. */
export function errorMessage(body, status) {
  const detail = body?.detail;
  if (typeof detail === "string") return detail;
  if (Array.isArray(detail) && detail.length) {
    return detail
      .map((d) => `${(d.loc ?? []).filter((p) => p !== "body").join(".")}: ${d.msg}`)
      .join("; ");
  }
  return `Request failed (${status})`;
}

async function request(path, options = {}) {
  let response;
  try {
    response = await fetch(`${BASE}${path}`, {
      ...options,
      headers: { "Content-Type": "application/json", ...options.headers },
    });
  } catch {
    throw new ApiError("Can't reach the prediction API. Is it running?", 0);
  }
  const body = await response.json().catch(() => null);
  if (!response.ok) throw new ApiError(errorMessage(body, response.status), response.status);
  return body;
}

const query = (params) => {
  const entries = Object.entries(params).filter(([, v]) => v !== undefined && v !== null);
  return entries.length ? `?${new URLSearchParams(entries)}` : "";
};

export const api = {
  routes: (mode) => request(`/routes${query({ mode })}`),
  stations: (mode = "all") => request(`/stations${query({ mode })}`),
  hotspots: (mode = "all", limit = 10) => request(`/hotspots${query({ mode, limit })}`),
  predict: (body) => request("/predict", { method: "POST", body: JSON.stringify(body) }),
};
