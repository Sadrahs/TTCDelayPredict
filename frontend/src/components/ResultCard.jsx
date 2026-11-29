import {
  WEATHER_LABELS, comparison, hourRange, minutes, percent, titleCase, weatherValue,
} from "../format.js";

const CONDITIONS = [
  ["is_rain", "Rain"], ["is_snow", "Snow"], ["is_freezing", "Freezing rain"],
  ["is_extreme_cold", "Extreme cold"],
];

function Comparison({ probability, usual }) {
  const top = Math.max(probability, usual) || 1;
  const rows = [
    { key: "now", label: "This hour", value: probability },
    { key: "usual", label: "Usual at this hour", value: usual },
  ];
  return (
    <div className="compare" role="img"
      aria-label={`This hour ${percent(probability)}, usually ${percent(usual)}`}>
      {rows.map((r) => (
        <div key={r.key} className={`compare-row ${r.key}`}>
          <span className="compare-label">{r.label}</span>
          <span className="compare-track">
            <span className="compare-bar" style={{ width: `${(r.value / top) * 100}%` }} />
          </span>
          <span className="compare-value">{percent(r.value)}</span>
        </div>
      ))}
    </div>
  );
}

export default function ResultCard({ result, label, station }) {
  const {
    delay_probability: probability, usual_probability: usual, elevated_risk: elevated,
    typical_delay_minutes: typical, weather, weather_assumed: assumed, base_rates_as_of: asOf,
  } = result;
  const conditions = CONDITIONS.filter(([key]) => weather[key]).map(([, name]) => name);
  const totals = [
    ["day_snow_cm", "snow today", "cm"], ["day_rain_mm", "rain today", "mm"],
    ["prev_day_snow_cm", "snow yesterday", "cm"],
  ].filter(([key]) => weather[key] > 0);

  return (
    <section className="panel result" aria-live="polite" aria-labelledby="result-title">
      <p className="eyebrow" id="result-title">
        {label}
        {station && ` at ${titleCase(station)}`} · {hourRange(result.hour_start)}
      </p>

      <div className="hero">
        <span className="hero-value">{percent(probability)}</span>
        <span className="hero-caption">chance of at least one delay on this route during the hour</span>
      </div>

      <div className="badges">
        {elevated ? (
          <span className="status warning">
            <svg aria-hidden="true" viewBox="0 0 16 16" width="16" height="16">
              <path d="M8 1.5 15 14H1z" fill="currentColor" />
              <path d="M8 6v4M8 11.6v.4" stroke="var(--status-ink)" strokeWidth="1.6" strokeLinecap="round" />
            </svg>
            Elevated risk
          </span>
        ) : (
          <span className="status neutral">
            <svg aria-hidden="true" viewBox="0 0 16 16" width="16" height="16">
              <circle cx="8" cy="8" r="6.5" fill="none" stroke="currentColor" strokeWidth="1.5" />
            </svg>
            Not elevated
          </span>
        )}
        <span className="muted">{comparison(probability, usual)}</span>
      </div>

      <Comparison probability={probability} usual={usual} />

      <dl className="facts">
        <div>
          <dt>Typical delay, if one happens</dt>
          <dd>
            <strong>{minutes(typical)}</strong>
            <span className="muted"> median. Half of delays run longer, and diversions can last an hour or more.</span>
          </dd>
        </div>
        <div>
          <dt>Weather used</dt>
          <dd>
            {Object.keys(WEATHER_LABELS).map((name) => (
              <span key={name} className="weather-chip">
                {WEATHER_LABELS[name]} {weatherValue(name, weather[name])}
                {assumed.includes(name) && <span className="muted"> (typical)</span>}
              </span>
            ))}
            <span className="weather-chip">
              {conditions.length ? conditions.join(", ") : "No precipitation"}
            </span>
            {totals.map(([key, name, unit]) => (
              <span key={key} className="weather-chip">{weather[key]} {unit} {name}</span>
            ))}
          </dd>
        </div>
      </dl>

      <p className="footnote">
        “Elevated” means the chance is at or above {percent(result.risk_threshold)}, the cut-off
        tuned for {result.mode} routes; treat it as a hint. Usual rates come from the 28 days of
        data ending {asOf}.
      </p>
    </section>
  );
}
