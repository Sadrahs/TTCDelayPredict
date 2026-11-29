import { describe, expect, it } from "vitest";
import {
  comparison, count, hourRange, minutes, percent, routeLabel, titleCase, torontoNow,
} from "./format.js";

describe("format", () => {
  it("title-cases station names", () => {
    expect(titleCase("BLOOR-YONGE")).toBe("Bloor-Yonge");
    expect(titleCase("ST CLAIR WEST")).toBe("St Clair West");
    expect(titleCase("QUEEN'S PARK")).toBe("Queen's Park");
    expect(titleCase("VAUGHAN MC")).toBe("Vaughan MC");
  });

  it("labels routes", () => {
    expect(routeLabel({ mode: "streetcar", route: "504", name: "King" })).toBe("504 King");
    expect(routeLabel({ mode: "bus", route: "56", name: null })).toBe("56");
    expect(routeLabel({ mode: "subway", route: "YU", name: "x" })).toBe("Line 1 Yonge-University");
  });

  it("formats numbers", () => {
    expect(percent(0.1929)).toBe("19%");
    expect(percent(0.004)).toBe("0.4%");
    expect(percent(0)).toBe("0%");
    expect(count(9876)).toBe("9,876");
    expect(count(227188)).toBe("227.2K");
    expect(minutes(7.94)).toBe("8 min");
    expect(minutes(0.2)).toBe("1 min");
    expect(minutes(null)).toBe("–");
  });

  it("compares with the usual rate", () => {
    expect(comparison(0.2, 0.1)).toBe("2.0× the usual rate");
    expect(comparison(0.1, 0.1)).toBe("About the usual rate");
    expect(comparison(0.05, 0.1)).toBe("Lower than usual");
    expect(comparison(0.05, 0)).toBe("Usually no delays at this hour");
  });

  it("shows the predicted hour in Toronto time", () => {
    expect(hourRange("2025-01-15T08:00:00-05:00")).toMatch(/Wed, Jan\.? 15, 2025, 8:00 a\.m\. to 9:00 a\.m\./);
  });

  it("gives the current Toronto time for the time picker", () => {
    expect(torontoNow(new Date("2025-07-01T16:05:00Z"))).toBe("2025-07-01T12:05");
  });
});
