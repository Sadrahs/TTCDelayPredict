import { fireEvent, render, screen } from "@testing-library/react";
import userEvent from "@testing-library/user-event";
import { describe, expect, it } from "vitest";
import HotspotChart from "./HotspotChart.jsx";

const rows = [
  { key: "KENNEDY", label: "Kennedy", value: 5270, details: [["Median", "10 min"]] },
  { key: "FINCH", label: "Finch", value: 3911, details: [["Median", "8 min"]] },
];

describe("HotspotChart", () => {
  it("draws bars scaled to the largest value with a hover tooltip", () => {
    const { container } = render(<HotspotChart title="Stations" rows={rows} columns={{ label: "Station" }} />);
    const bars = container.querySelectorAll(".bar");
    expect(Number(bars[0].style.getPropertyValue("--ratio"))).toBe(1);
    expect(Number(bars[1].style.getPropertyValue("--ratio"))).toBeCloseTo(3911 / 5270);
    expect(screen.queryByRole("tooltip")).not.toBeInTheDocument();
    fireEvent.mouseEnter(screen.getByText("Finch").closest("li"));
    expect(screen.getByRole("tooltip")).toHaveTextContent("Delays: 3,911");
  });

  it("switches to a table", async () => {
    const user = userEvent.setup();
    render(<HotspotChart title="Stations" rows={rows} columns={{ label: "Station" }} />);
    await user.click(screen.getByRole("button", { name: "Table" }));
    expect(screen.getByRole("columnheader", { name: "Station" })).toBeInTheDocument();
    expect(screen.getByRole("cell", { name: "5,270" })).toBeInTheDocument();
  });
});
