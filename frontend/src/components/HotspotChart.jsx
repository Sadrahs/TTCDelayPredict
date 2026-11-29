import { useId, useState } from "react";
import { count, fullCount } from "../format.js";

/**
 * Ranked horizontal bars, one series. Each row: {key, label, value, details: [[name, text]]}.
 * Hover or keyboard focus shows a row's details; "Table" lists every column.
 */
export default function HotspotChart({ title, subtitle, rows, valueLabel = "Delays", columns }) {
  const id = useId();
  const [active, setActive] = useState(null);
  const [asTable, setAsTable] = useState(false);
  const top = Math.max(...rows.map((r) => r.value), 1);

  return (
    <section className="panel chart" aria-labelledby={`${id}-title`}>
      <header className="chart-head">
        <div>
          <h3 id={`${id}-title`}>{title}</h3>
          {subtitle && <p className="muted">{subtitle}</p>}
        </div>
        <button type="button" className="ghost" aria-pressed={asTable}
          onClick={() => setAsTable((t) => !t)}>
          {asTable ? "Chart" : "Table"}
        </button>
      </header>

      {rows.length === 0 ? (
        <p className="muted">No recorded delays.</p>
      ) : asTable ? (
        <div className="table-wrap">
          <table>
            <thead>
              <tr>
                <th scope="col">{columns.label}</th>
                <th scope="col" className="num">{valueLabel}</th>
                {rows[0].details.map(([name]) => <th key={name} scope="col">{name}</th>)}
              </tr>
            </thead>
            <tbody>
              {rows.map((r) => (
                <tr key={r.key}>
                  <th scope="row">{r.label}</th>
                  <td className="num">{fullCount(r.value)}</td>
                  {r.details.map(([name, text]) => <td key={name}>{text}</td>)}
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      ) : (
        <ol className="bars" onMouseLeave={() => setActive(null)}>
          {rows.map((r) => (
            <li
              key={r.key}
              tabIndex={0}
              className={active === r.key ? "active" : undefined}
              onMouseEnter={() => setActive(r.key)}
              onFocus={() => setActive(r.key)}
              onBlur={() => setActive(null)}
              aria-label={`${r.label}: ${fullCount(r.value)} ${valueLabel.toLowerCase()}, ${r.details
                .map(([name, text]) => `${name.toLowerCase()} ${text}`).join(", ")}`}
            >
              <span className="bar-label">{r.label}</span>
              <span className="bar-track">
                <span className="bar" style={{ "--ratio": r.value / top }} />
                <span className="bar-value">{count(r.value)}</span>
              </span>
              {active === r.key && (
                <span className="tooltip" role="tooltip">
                  <strong>{r.label}</strong>
                  <span>{valueLabel}: {fullCount(r.value)}</span>
                  {r.details.map(([name, text]) => <span key={name}>{name}: {text}</span>)}
                </span>
              )}
            </li>
          ))}
        </ol>
      )}
    </section>
  );
}
