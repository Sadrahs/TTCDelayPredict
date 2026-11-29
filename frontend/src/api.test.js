import { afterEach, describe, expect, it, vi } from "vitest";
import { ApiError, api, errorMessage } from "./api.js";

afterEach(() => vi.unstubAllGlobals());

const reply = (status, body) =>
  vi.fn().mockResolvedValue({ ok: status < 400, status, json: async () => body });

describe("api", () => {
  it("reads FastAPI error bodies", () => {
    expect(errorMessage({ detail: "No model" }, 404)).toBe("No model");
    expect(errorMessage({ detail: [{ loc: ["body", "weather", "temp_c"], msg: "too high" }] }, 422))
      .toBe("weather.temp_c: too high");
    expect(errorMessage(null, 500)).toBe("Request failed (500)");
  });

  it("builds query strings and posts JSON", async () => {
    const fetch = reply(200, { ok: true });
    vi.stubGlobal("fetch", fetch);
    await api.hotspots("bus", 5);
    expect(fetch.mock.calls[0][0]).toBe("/api/hotspots?mode=bus&limit=5");
    await api.routes();
    expect(fetch.mock.calls[1][0]).toBe("/api/routes");
    await api.predict({ mode: "bus" });
    expect(fetch.mock.calls[2][1]).toMatchObject({ method: "POST", body: '{"mode":"bus"}' });
  });

  it("turns failures into ApiError", async () => {
    vi.stubGlobal("fetch", reply(404, { detail: "No model for bus route '1'." }));
    await expect(api.predict({})).rejects.toMatchObject({ status: 404, message: "No model for bus route '1'." });
    vi.stubGlobal("fetch", vi.fn().mockRejectedValue(new TypeError("network")));
    await expect(api.routes()).rejects.toBeInstanceOf(ApiError);
  });
});
