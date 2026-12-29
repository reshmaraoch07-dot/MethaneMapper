export const pct = (x) => `${Math.round(x * 100)}%`
// A confidence is never shown as a certainty.
export const conf = (x) => (x > 0.99 ? '>99%' : pct(x))
export const day = (d) => new Date(d + 'T00:00').toLocaleDateString('en-IN', { day: 'numeric', month: 'short' })
export const tph = (x) => (x < 10 ? x.toFixed(1) : Math.round(x).toString())
export const coords = (h) => `${h.lat.toFixed(2)}° N, ${h.lon.toFixed(2)}° E`

export const TIERS = [
  { id: 'high', label: 'High', range: '80% or more', min: 0.8 },
  { id: 'medium', label: 'Medium', range: '50–79%', min: 0.5 },
  { id: 'low', label: 'Low', range: 'under 50%', min: 0 },
]
export const tier = (c) => TIERS.find((t) => c >= t.min)

export const PATTERN = { persistent: 'Seen on 3 or more days', repeat: 'Seen on 2 days', single: 'Seen on 1 day' }

export async function get(url, signal) {
  const r = await fetch(url, { signal })
  if (!r.ok) throw new Error(`${url} returned ${r.status}`)
  return r.json()
}
