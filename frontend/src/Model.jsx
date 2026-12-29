import { pct } from './lib'

function Reliability({ rows }) {
  const S = 300, L = 40, B = 34, T = 10
  const x = (v) => L + v * (S - L - 10), y = (v) => T + (1 - v) * (S - T - B)
  return (
    <svg viewBox={`0 0 ${S} ${S}`} role="img" aria-label="Stated confidence against how often detections were real; values are in the table">
      {[0, 0.25, 0.5, 0.75, 1].map((v) => (
        <g key={v}>
          <line className="grid" x1={L} x2={x(1)} y1={y(v)} y2={y(v)} />
          <text x={L - 6} y={y(v) + 3.5} textAnchor="end">{pct(v)}</text>
          <text x={x(v)} y={S - B + 15} textAnchor="middle">{pct(v)}</text>
        </g>
      ))}
      <line className="ideal" x1={x(0)} y1={y(0)} x2={x(1)} y2={y(1)} />
      <polyline className="series" points={rows.map((r) => `${x(r.predicted)},${y(r.observed)}`).join(' ')} />
      {rows.map((r) => <circle key={r.predicted} className="mark" cx={x(r.predicted)} cy={y(r.observed)} r="5"><title>{`Said ${pct(r.predicted)}, real ${pct(r.observed)} of the time (${r.n} detections)`}</title></circle>)}
      <text x={x(0.5)} y={S - 3} textAnchor="middle">Confidence the model stated</text>
    </svg>
  )
}

function RealCheck({ v, nDays }) {
  const rows = [['Our hotspots', v.match.all.rate], ['Ours, seen on 2+ days', v.match.repeat.rate], ['Random points nearby', v.match.all.nearby.rate], ['Random points anywhere', v.match.all.anywhere.rate]]
  return (
    <section className="wide">
      <h2>Real-world check: do hotspots match published plumes?</h2>
      <p className="muted">Share with a plume from the <a href={v.url}>2021 list by Schuit et al.</a> within {v.radius_km} km.</p>
      <div className="hbars long">
        {rows.map(([k, x], i) => <div key={k}><span>{k}</span><span className="track"><i className={i > 1 ? 'null' : ''} style={{ width: pct(x) }} /></span><b>{pct(x)}</b></div>)}
      </div>
      <p className="after">Our hotspots match far more often than luck would explain ({v.match.all.matched} of {v.match.all.hotspots}). In the other direction, we found {v.clusters.found} of the {v.clusters.visible} places with repeated 2021 plumes that were visible in these {nDays} days.</p>
      <p className="muted">This supports the locations but does not prove any single leak. Both studies use the same satellite, so they can share its errors, and the list is from five years earlier.</p>
    </section>
  )
}

export default function Model({ metrics: m, validation: v, nDays }) {
  const { model, baseline } = m.objects
  const rows = [
    ['Detections that are real plumes', pct(model.precision), pct(baseline.precision)],
    ['Plumes found', pct(model.recall), pct(baseline.recall)],
    ['Combined score (F1)', model.f1.toFixed(2), baseline.f1.toFixed(2)],
    ['Average precision per map cell', m.cell_average_precision.model.toFixed(2), m.cell_average_precision.baseline.toFixed(2)],
  ]
  return (
    <main className="model">
      <section className="wide note">
        <h2>How these numbers were measured</h2>
        <p>Nobody has a complete list of real leaks over India, so accuracy is measured on <b>simulated plumes</b> placed in real cloud, terrain, brightness and wind conditions from days the model never trained on. Accuracy on real leaks is not known, and is probably lower.</p>
      </section>
      {v && <RealCheck v={v} nDays={nDays} />}
      <section>
        <h2>AI model against a simple rule</h2>
        <p className="muted">The simple rule marks any area far above the scene’s noise level. {model.plumes} test plumes in {m.scenes.test} scenes.</p>
        <table>
          <thead><tr><th>Measure</th><th>AI model</th><th>Simple rule</th></tr></thead>
          <tbody>{rows.map(([a, b, c]) => <tr key={a}><td>{a}</td><td><b>{b}</b></td><td>{c}</td></tr>)}</tbody>
        </table>
      </section>
      <section>
        <h2>Plumes found, by leak size</h2>
        <p className="muted">Smaller leaks are often missed at this satellite’s resolution.</p>
        <div className="hbars">
          {m.recall_by_rate_t_h.map((r) => (
            <div key={r.range} title={`${r.n} test plumes`}><span>{r.range.replace('-', '–')} t/h</span><span className="track"><i style={{ width: pct(r.recall) }} /></span><b>{pct(r.recall)}</b></div>
          ))}
        </div>
      </section>
      <section>
        <h2>Can you trust the confidence score?</h2>
        <p className="muted">On the dashed line, 80% confidence means right 80% of the time. The average gap is {(m.confidence_ece * 100).toFixed(1)} points.</p>
        <div className="reli">
          <Reliability rows={m.confidence_reliability} />
          <table>
            <thead><tr><th>Stated</th><th>Real</th><th>Count</th></tr></thead>
            <tbody>{m.confidence_reliability.map((r) => <tr key={r.predicted}><td>{pct(r.predicted)}</td><td>{pct(r.observed)}</td><td>{r.n}</td></tr>)}</tbody>
          </table>
        </div>
      </section>
      <section>
        <h2>Emission rate</h2>
        <p><b>{pct(m.rate_interval_coverage)}</b> of true rates fell inside the 90% range. The typical estimate is off by a factor of <b>{m.rate_median_error_factor.toFixed(1)}</b>, so treat rates as rough sizes.</p>
        <h2>Limits</h2>
        <ul>
          <li>A satellite pixel covers about 5.5 × 7 km. The map shows an area to investigate, not a building.</li>
          <li>Spread-out sources such as rice fields, wetlands and cattle are treated as background.</li>
          <li>{nDays} days in one season show short-term change, not a yearly trend.</li>
        </ul>
      </section>
    </main>
  )
}
