import { render, screen } from "@testing-library/react";
import { describe, expect, it } from "vitest";
import ResultCard from "./ResultCard.jsx";

const result = {
  route_key: "streetcar:504", mode: "streetcar", route: "504",
  hour_start: "2025-01-15T08:00:00-05:00", delay_probability: 0.1929, usual_probability: 0.1429,
  elevated_risk: true, risk_threshold: 0.1787, typical_delay_minutes: 7.9,
  weather: { temp_c: -8, wind_speed_kmh: 15, visibility_km: 24.1, is_rain: 0, is_snow: 1,
    is_freezing: 0, is_extreme_cold: 0, day_rain_mm: 0, day_snow_cm: 6, prev_day_snow_cm: 0 },
  weather_assumed: ["wind_speed_kmh", "visibility_km"], base_rates_as_of: "2024-12-31",
};

describe("ResultCard", () => {
  it("shows the prediction", () => {
    const { container } = render(<ResultCard result={result} label="504 King" />);
    expect(container.querySelector(".hero-value")).toHaveTextContent("19%");
    expect(screen.getByRole("img")).toHaveAccessibleName("This hour 19%, usually 14%");
    expect(screen.getByText("Elevated risk")).toBeInTheDocument();
    expect(screen.getByText("1.3× the usual rate")).toBeInTheDocument();
    expect(screen.getByText("8 min")).toBeInTheDocument();
    expect(screen.getByText("Snow")).toBeInTheDocument();
    expect(screen.getByText("6 cm snow today")).toBeInTheDocument();
    expect(screen.getAllByText("(typical)")).toHaveLength(2);
    expect(screen.getByText(/504 King/)).toHaveTextContent("Jan");
  });

  it("names the station and a normal risk", () => {
    render(<ResultCard result={{ ...result, elevated_risk: false, mode: "subway" }}
      label="Line 1 Yonge-University" station="ST CLAIR WEST" />);
    expect(screen.getByText("Not elevated")).toBeInTheDocument();
    expect(screen.getByText(/at St Clair West/)).toBeInTheDocument();
  });
});
