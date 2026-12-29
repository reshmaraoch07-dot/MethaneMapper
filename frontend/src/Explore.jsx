import { useEffect, useMemo, useState } from 'react'
import { CircleMarker, ImageOverlay, MapContainer, Popup, Rectangle, TileLayer, Tooltip, useMap, useMapEvents } from 'react-leaflet'
import { TIERS, conf, coords, day as fmtDay, get, pct, tier, tph } from './lib'
import Detail from './Detail'

const LAYER_TEXT = {
  anomaly: ['Methane above background', 'How far each cell is above or below its surroundings'],
  xch4: ['Total methane', 'Average methane in the air column'],
  probability: ['AI plume probability', 'How likely each cell is part of a plume'],
  uncertainty: ['AI uncertainty', 'Where the model is least sure'],
  none: ['No layer', ''],
}

function FlyTo({ spot }) {
  const map = useMap()
  useEffect(() => {
    if (spot) map.flyTo([spot.lat, spot.lon], Math.max(map.getZoom(), 7), { duration: 0.6 })
  }, [spot, map])
  return null
}

function Inspect({ day, bounds }) {
  const [p, setP] = useState(null)
  useMapEvents({
    click({ latlng: { lat, lng } }) {
      const [[s, w], [n, e]] = bounds
      if (lat < s || lat >= n || lng < w || lng >= e) return setP(null)
      get(`/api/point?day=${day}&lat=${lat}&lon=${lng}`).then((v) => setP({ lat, lng, day, v })).catch(() => setP(null))
    },
  })
  if (!p || p.day !== day) return null
  const { v } = p
  return (
    <Popup position={[p.lat, p.lng]} eventHandlers={{ remove: () => setP(null) }}>
      <strong>{p.lat.toFixed(2)}° N, {p.lng.toFixed(2)}° E</strong><br />
      {v.xch4 === null ? 'No reading here on this day (cloud, water or no pass)' : (
        <>Methane: {Math.round(v.xch4)} ppb<br />Against background: {v.anomaly > 0 ? '+' : ''}{Math.round(v.anomaly)} ppb<br />Plume probability: {pct(v.probability)}</>
      )}
    </Popup>
  )
}

export default function Explore({ config, scenes, hotspots, validation }) {
  const [day, setDay] = useState(scenes[0]?.day)
  const [allDays, setAllDays] = useState(true)
  const [layer, setLayer] = useState('anomaly')
  const [minConf, setMinConf] = useState(0.5)
  const [selected, setSelected] = useState(null)
  const [playing, setPlaying] = useState(false)

  useEffect(() => {
    if (!playing) return
    const t = setInterval(() => setDay((d) => scenes[(scenes.findIndex((s) => s.day === d) + 1) % scenes.length].day), 1500)
    return () => clearInterval(t)
  }, [playing, scenes])

  // What each hotspot looks like in the current view: its strongest day, or the chosen day.
  const spots = useMemo(() => hotspots.flatMap((h) => {
    const ds = h.detections.filter((d) => (allDays || d.day === day) && d.confidence >= minConf)
    if (!ds.length) return []
    const d = ds.reduce((a, b) => (b.confidence > a.confidence ? b : a))
    return [{ h, d, lat: d.lat, lon: d.lon }]
  }).sort((a, b) => (allDays && b.h.days_detected - a.h.days_detected) || b.d.confidence - a.d.confidence),
  [hotspots, day, allDays, minConf])

  const perDay = useMemo(() => scenes.map((s) => ({
    ...s, n: hotspots.reduce((n, h) => n + h.detections.filter((d) => d.day === s.day && d.confidence >= minConf).length, 0),
  })), [scenes, hotspots, minConf])
  const maxN = Math.max(1, ...perDay.map((d) => d.n))
  const pick = hotspots.find((h) => h.id === selected)
  const pickSpot = useMemo(() => pick && { lat: pick.lat, lon: pick.lon }, [pick])
  const info = config.layers[layer]
  const choose = (d) => { setAllDays(false); setDay(d) }

  return (
    <main className="explore">
      <section className="controls" aria-label="Filters">
        <label>Map layer
          <select value={layer} onChange={(e) => setLayer(e.target.value)}>
            {Object.entries(LAYER_TEXT).map(([k, [t]]) => <option key={k} value={k}>{t}</option>)}
          </select>
        </label>
        <label>Minimum confidence: {pct(minConf)}
          <input type="range" min="0" max="0.95" step="0.05" value={minConf} onChange={(e) => setMinConf(+e.target.value)} />
        </label>
        <div className="days">
          <button className="toggle" aria-pressed={allDays} onClick={() => { setAllDays(true); setPlaying(false) }}>All days</button>
          <button className="toggle" aria-pressed={playing} onClick={() => { setAllDays(false); setPlaying(!playing) }}>{playing ? 'Pause' : 'Play days'}</button>
          <div className={perDay.length > 12 ? 'bars many' : 'bars'} role="group" aria-label="Detections per day">
            {perDay.map((d) => (
              <button key={d.day} aria-pressed={!allDays && d.day === day} onClick={() => { choose(d.day); setPlaying(false) }}
                title={`${fmtDay(d.day)}: ${d.n} detections, ${pct(d.coverage)} of the map observed`}>
                <span className="n">{d.n}</span>
                <span className="bar" style={{ height: `${(d.n / maxN) * 28}px` }} />
                <span>{perDay.length > 12 ? +d.day.slice(8) : fmtDay(d.day)}</span>
              </button>
            ))}
          </div>
        </div>
      </section>

      <section className="mapwrap" aria-label="Map">
        <MapContainer bounds={config.bounds} minZoom={4} maxZoom={11} preferCanvas>
          <TileLayer url="https://tile.openstreetmap.org/{z}/{x}/{y}.png"
            attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a> contributors | Contains modified Copernicus Sentinel data 2026' />
          <Rectangle bounds={config.bounds} pathOptions={{ color: '#666', weight: 1, fill: false, interactive: false }} />
          {layer !== 'none' && <ImageOverlay key={layer} url={`/api/layers/${day}/${layer}.png`} bounds={config.bounds} opacity={0.75} className="pixels" />}
          <Inspect day={day} bounds={config.bounds} />
          {[...spots].reverse().map(({ h, d }) => {
            const t = tier(d.confidence).id
            return (
              <CircleMarker key={`${h.id}-${h.id === selected}`} center={[d.lat, d.lon]} radius={{ high: 10, medium: 7, low: 5 }[t] + (h.id === selected ? 4 : 0)}
                pathOptions={{ color: h.id === selected ? '#191919' : '#fff', weight: h.id === selected ? 3 : 2, fillColor: { high: '#dc3c3d', medium: '#fbb315', low: '#8a8a8a' }[t], fillOpacity: 1 }}
                bubblingMouseEvents={false} eventHandlers={{ click: () => setSelected(h.id) }}>
                <Tooltip>{h.place}<br />{conf(d.confidence)} confidence, {fmtDay(d.day)}</Tooltip>
              </CircleMarker>
            )
          })}
          <FlyTo spot={pickSpot} />
        </MapContainer>
        <div className="legend">
          <strong>Hotspot confidence</strong>
          {TIERS.map((t) => <div key={t.id}><i className={`dot ${t.id}`} /> {t.label} <span className="muted">{t.range}</span></div>)}
          {info && (
            <>
              <strong>{LAYER_TEXT[layer][0]}, {fmtDay(day)}</strong>
              <div className="ramp" style={{ background: `linear-gradient(90deg, ${info.stops.join(',')})` }} />
              <div className="rampends"><span>{info.min}</span><span>{info.unit}</span><span>{info.max > 0 && info.min < 0 ? '+' : ''}{info.max}</span></div>
              <span className="muted">Blank areas had no usable reading. Click the map for values.</span>
            </>
          )}
        </div>
      </section>

      <aside>
        {pick ? <Detail key={pick.id} h={pick} known={validation?.hotspots[pick.id]} radius={validation?.radius_km} onClose={() => setSelected(null)} onDay={choose} /> : (
          <>
            <h2>{spots.length} potential {spots.length === 1 ? 'hotspot' : 'hotspots'} {allDays ? 'over all days' : `on ${fmtDay(day)}`}</h2>
            <p className="muted">
              {allDays ? `${spots.filter((s) => s.h.days_detected > 1).length} were seen on more than one day.` : `The satellite could see ${pct(scenes.find((s) => s.day === day).coverage)} of the map on this day.`}
              {' '}These are leads to check, not confirmed leaks.
            </p>
            <ul className="list">
              {spots.map(({ h, d }) => (
                <li key={h.id}>
                  <button onClick={() => setSelected(h.id)}>
                    <i className={`dot ${tier(d.confidence).id}`} />
                    <span><b>{h.place}</b><small>{coords(d)}, about {tph(d.rate)} t/h{d.surface_flag ? ', check surface' : ''}</small></span>
                    <span className="right"><b>{conf(d.confidence)}</b><small>{h.days_detected} {h.days_detected === 1 ? 'day' : 'days'}</small></span>
                  </button>
                </li>
              ))}
            </ul>
            {!spots.length && <p>Nothing at this confidence. Lower the minimum confidence to see weaker candidates.</p>}
            <a className="button" href={`/api/detections.csv?min_confidence=${minConf}`}>Download as CSV</a>
          </>
        )}
      </aside>
    </main>
  )
}
