import { useState } from 'react'
import { PATTERN, conf, coords, day as fmtDay, pct, tier, tph } from './lib'

const STATUS = { detected: ['●', 'Detected'], clear: ['○', 'Visible, nothing found'], no_data: ['–', 'Cloud or no reading'] }

function RateChart({ h }) {
  const [hover, setHover] = useState(null)
  const W = 320, H = 150, L = 34, B = 22, T = 10
  const max = Math.max(...h.detections.map((d) => d.rate_high)) * 1.08
  const step = [5, 10, 20, 25, 50, 100, 200, 250, 500, 1000].find((s) => max / s <= 5) ?? 2000
  const slot = (W - L) / h.history.length
  const x = (i) => L + ((i + 0.5) / h.history.length) * (W - L)
  const y = (v) => T + (1 - v / max) * (H - T - B)
  return (
    <figure>
      <figcaption>Estimated emission rate, tonnes per hour <span className="muted">(line = 90% range)</span></figcaption>
      <svg viewBox={`0 0 ${W} ${H}`} role="img" aria-label="Estimated emission rate by day; values are in the table below">
        {Array.from({ length: Math.floor(max / step) + 1 }, (_, i) => i * step).map((v) => (
          <g key={v}><line className="grid" x1={L} x2={W} y1={y(v)} y2={y(v)} /><text x={L - 5} y={y(v) + 3.5} textAnchor="end">{v}</text></g>
        ))}
        {h.history.map((d, i) => (h.history.length <= 12 || i === 0 || (i + 1) % 5 === 0) && <text key={d.day} x={x(i)} y={H - 6} textAnchor="middle">{+d.day.slice(8)}</text>)}
        {h.detections.map((d) => {
          const i = h.history.findIndex((s) => s.day === d.day)
          return (
            <g key={d.day} onMouseEnter={() => setHover(d)} onMouseLeave={() => setHover(null)}>
              <rect x={x(i) - slot / 2} y={T} width={slot} height={H - T - B} fill="transparent" />
              <line className="range" x1={x(i)} x2={x(i)} y1={y(d.rate_low)} y2={y(d.rate_high)} />
              <circle className="mark" cx={x(i)} cy={y(d.rate)} r={h.history.length > 12 ? 3.5 : 4.5} />
            </g>
          )
        })}
      </svg>
      <p className="readout">{hover ? `${fmtDay(hover.day)}: ${tph(hover.rate)} t/h, likely ${tph(hover.rate_low)}–${tph(hover.rate_high)}` : `Days of ${new Date(h.history[0].day).toLocaleDateString('en-IN', { month: 'long' })}. Hover a point for values.`}</p>
    </figure>
  )
}

export default function Detail({ h, known, radius, onClose, onDay }) {
  const best = h.detections.reduce((a, b) => (b.confidence > a.confidence ? b : a))
  const total = best.aleatoric + best.epistemic
  const from = Math.round((Math.atan2(-best.wind_u, -best.wind_v) * 180 / Math.PI + 360) % 360)
  const compass = ['north', 'north-east', 'east', 'south-east', 'south', 'south-west', 'west', 'north-west'][Math.round(from / 45) % 8]
  return (
    <div className="detail">
      <button className="back" onClick={onClose}>← All hotspots</button>
      <h2>{h.place}</h2>
      <p className="muted">{coords(h)}. {PATTERN[h.pattern]}.</p>

      <div className="hero">
        <span className="big">{conf(best.confidence)}</span>
        <span><i className={`dot ${tier(best.confidence).id}`} /> {tier(best.confidence).label} confidence on {fmtDay(best.day)}</span>
      </div>
      {best.surface_flag === 1 && (
        <p className="warn"><b>⚠ Check this one.</b> The signal follows the brightness of the ground, which can look like methane when there is none.</p>
      )}

      {known && (
        <p>{known.plumes > 0
          ? <><b>✓ Seen before.</b> Scientists published {known.plumes} {known.plumes === 1 ? 'plume' : 'plumes'} within {radius} km in 2021. Their likely source type: {known.type.toLowerCase()}.</>
          : <><b>Not in the 2021 list.</b> No published plume within {radius} km, so this is either new or a false signal.</>}</p>
      )}

      <h3>Day by day</h3>
      <ol className="strip">
        {h.history.map((d) => (
          <li key={d.day}>
            <button className={d.status} onClick={() => onDay(d.day)} title={`${fmtDay(d.day)}: ${STATUS[d.status][1]}`} aria-label={`${fmtDay(d.day)}: ${STATUS[d.status][1]}`}>
              {STATUS[d.status][0]}<small>{+d.day.slice(8)}</small>
            </button>
          </li>
        ))}
      </ol>
      <p className="muted key">{Object.values(STATUS).map(([s, t]) => <span key={t}>{s} {t}</span>)}</p>

      <h3>How often is it active?</h3>
      <div className="interval" role="img" aria-label={`Between ${pct(h.persistence_low)} and ${pct(h.persistence_high)}, best estimate ${pct(h.persistence)}`}>
        <span className="span" style={{ left: pct(h.persistence_low), width: `${(h.persistence_high - h.persistence_low) * 100}%` }} />
        <span className="point" style={{ left: `${h.persistence * 100}%` }} />
      </div>
      <p>On {pct(h.persistence)} of visible days, with a 90% range of {pct(h.persistence_low)} to {pct(h.persistence_high)}. Cloudy days make this range wider.</p>

      <h3>How strong is it?</h3>
      <RateChart h={h} />

      <h3>Why is the AI unsure?</h3>
      <p>{total < 0.02 ? 'Uncertainty is very low here.' : `${pct(best.aleatoric / total)} comes from noise in the satellite data and ${pct(best.epistemic / total)} from the five networks disagreeing with each other.`}</p>

      <h3>Measurements</h3>
      <div className="scroll">
        <table>
          <thead><tr><th>Day</th><th>Confidence</th><th>Rate, t/h (90% range)</th><th>Peak, ppb</th><th>Area, km²</th></tr></thead>
          <tbody>
            {h.detections.map((d) => (
              <tr key={d.day}><td>{fmtDay(d.day)}</td><td>{conf(d.confidence)}</td><td>{tph(d.rate)} ({tph(d.rate_low)}–{tph(d.rate_high)})</td><td>+{Math.round(d.peak_ppb)}</td><td>{Math.round(d.area_km2).toLocaleString('en-IN')}</td></tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted">Wind on {fmtDay(best.day)}: {best.wind_speed.toFixed(1)} m/s from the {compass}. The source is probably on that side of the hotspot.</p>
    </div>
  )
}
