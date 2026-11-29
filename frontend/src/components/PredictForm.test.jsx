import { render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it, vi } from "vitest";
import PredictForm, { buildRequest, stationChoices } from "./PredictForm.jsx";

const routes = [
  { route_key: "streetcar:504", mode: "streetcar", route: "504", name: "King", rate_28d: 0.1 },
  { route_key: "streetcar:501", mode: "streetcar", route: "501", name: "Queen", rate_28d: 0.1 },
  { route_key: "bus:29", mode: "bus", route: "29", name: "Dufferin", rate_28d: 0.05 },
  { route_key: "subway:YU", mode: "subway", route: "YU", name: null, rate_28d: 0.2 },
  { route_key: "subway:BD", mode: "subway", route: "BD", name: null, rate_28d: 0.2 },
];
const stations = [
  { station: "BLOOR-YONGE", lines: ["YU", "BD"], lat: 43.67, lon: -79.39 },
  { station: "KENNEDY", lines: ["BD", "SRT"], lat: 43.73, lon: -79.26 },
  { station: "MCCOWAN", lines: ["SRT"], lat: 43.77, lon: -79.25 },
];

describe("buildRequest", () => {
  it("leaves out blank weather", () => {
    const weather = { temp_c: "", rain: false, snow: true, freezing: false,
      day_rain_mm: "", day_snow_cm: "6", prev_day_snow_cm: "" };
    expect(buildRequest({ mode: "bus", route: "29", datetime: "2025-01-15T08:30", weather }))
      .toEqual({ mode: "bus", route: "29", datetime: "2025-01-15T08:30",
        weather: { snow: true, day_snow_cm: 6 } });
  });

  it("keeps a temperature of zero", () => {
    const weather = { temp_c: "0", rain: false, snow: false, freezing: false,
      day_rain_mm: "", day_snow_cm: "", prev_day_snow_cm: "" };
    expect(buildRequest({ mode: "bus", route: "29", datetime: "x", weather }).weather)
      .toEqual({ temp_c: 0 });
  });
});

describe("stationChoices", () => {
  it("keeps modeled lines only and drops stations without one", () => {
    expect(stationChoices(stations, routes).map((s) => [s.station, s.lines]))
      .toEqual([["BLOOR-YONGE", ["YU", "BD"]], ["KENNEDY", ["BD"]]]);
  });
});

describe("PredictForm", () => {
  it("submits a streetcar route with weather", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    render(<PredictForm routes={routes} stations={stations} busy={false} onSubmit={onSubmit} />);
    const options = screen.getAllByRole("option").map((o) => o.textContent);
    expect(options).toEqual(["Choose a streetcar route", "501 Queen", "504 King"]);
    await user.selectOptions(screen.getByLabelText("Route"), "504");
    await user.click(screen.getByText("Weather (optional)"));
    await user.type(screen.getByLabelText("Temperature (°C)"), "-8");
    await user.click(screen.getByLabelText("Snow"));
    await user.click(screen.getByRole("button", { name: "Check delay risk" }));
    const [body, context] = onSubmit.mock.calls[0];
    expect(body).toMatchObject({ mode: "streetcar", route: "504", weather: { temp_c: -8, snow: true } });
    expect(context).toEqual({ label: "504 King", station: undefined });
  });

  it("maps a subway station to its line", async () => {
    const user = userEvent.setup();
    const onSubmit = vi.fn();
    render(<PredictForm routes={routes} stations={stations} busy={false} onSubmit={onSubmit} />);
    await user.click(screen.getByLabelText("Subway"));
    const submit = screen.getByRole("button", { name: "Check delay risk" });
    expect(submit).toBeDisabled();
    await user.selectOptions(screen.getByLabelText("Station"), "BLOOR-YONGE");
    await user.selectOptions(screen.getByLabelText("Line"), "BD");
    await user.click(submit);
    expect(onSubmit.mock.calls[0][0]).toMatchObject({ mode: "subway", route: "BD" });
    expect(onSubmit.mock.calls[0][1]).toEqual({ label: "Line 2 Bloor-Danforth", station: "BLOOR-YONGE" });

    await user.selectOptions(screen.getByLabelText("Station"), "KENNEDY");
    expect(screen.queryByLabelText("Line")).not.toBeInTheDocument();  // one modeled line
    await user.click(submit);
    expect(onSubmit.mock.calls[1][0].route).toBe("BD");
  });
});
