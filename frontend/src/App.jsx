import { useEffect, useMemo, useState } from 'react'
import { get } from './lib'
import Explore from './Explore'
import Model from './Model'

export default function App() {
  const [data, setData] = useState(null)
  const [error, setError] = useState(null)
  const [tab, setTab] = useState('map')

  useEffect(() => {
    const c = new AbortController()
    Promise.all(['config', 'scenes', 'hotspots', 'metrics', 'validation'].map((k) => get(`/api/${k}`, c.signal)))
      .then(([config, scenes, hotspots, metrics, validation]) => setData({ config, scenes, hotspots, metrics, validation }))
      .catch((e) => e.name !== 'AbortError' && setError(e.message))
    return () => c.abort()
  }, [])

  const period = useMemo(() => {
    if (!data?.scenes.length) return ''
    const f = (d) => new Date(d + 'T00:00').toLocaleDateString('en-IN', { day: 'numeric', month: 'long', year: 'numeric' })
    return `${f(data.scenes[0].day)} to ${f(data.scenes.at(-1).day)}`
  }, [data])

  return (
    <div className="app">
      <header>
        <div>
          <h1>Methane Watch India</h1>
          <p className="muted">Potential methane hotspots in Sentinel-5P satellite data{period && `, ${period}`}</p>
        </div>
        <nav aria-label="Views">
          {[['map', 'Map'], ['model', 'Model accuracy']].map(([id, label]) => (
            <button key={id} aria-current={tab === id ? 'page' : undefined} onClick={() => setTab(id)}>{label}</button>
          ))}
        </nav>
      </header>
      {error && (
        <main className="message">
          <h2>Could not load the data</h2>
          <p>Check that the API is running on port 8000 and that the pipeline has been run. ({error})</p>
        </main>
      )}
      {!error && !data && <main className="message"><p>Loading satellite data…</p></main>}
      {data && (tab === 'map' ? <Explore {...data} /> : <Model metrics={data.metrics} validation={data.validation} nDays={data.scenes.length} />)}
    </div>
  )
}
