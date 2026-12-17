import { useMemo, useState } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Async, Bar, Card, Select, Table } from '../components/ui'
import { useApi } from '../hooks'
import { ACCENT, AXIS, GRID, INK3, TICK, TOOLTIP, fmt } from '../theme'

const FEATURES: [string, string, number][] = [
  ['financial_health_score', 'Financial health', 2], ['capacity_load', 'Capacity load', 2], ['fill_rate', 'Fill rate', 2],
  ['recent_lead_time_days', 'Lead time (d)', 1], ['recent_on_time_rate', 'On-time', 2], ['defect_rate', 'Defects', 3],
  ['active_disruption', 'Disrupted now', 0], ['weeks_since_last_disruption', 'Wks since disr.', 0],
]

export default function RiskPage({ week, onSimulate }: { week: number; onSimulate: (s: string) => void }) {
  const [horizon, setHorizon] = useState(3)
  const [query, setQuery] = useState('')
  const [flaggedOnly, setFlaggedOnly] = useState(false)
  const [selected, setSelected] = useState<string | null>(null)
  const risk = useApi(() => api.risk(week, horizon), [week, horizon])
  const exposure = useApi(() => api.analyticsNodes('supplier', 'demand_exposure_units', 1000), [])
  const expMap = useMemo(() => new Map(exposure.data?.map((r) => [r.node_id, r]) ?? []), [exposure.data])
  const sel = selected ?? risk.data?.rows[0]?.supplier_id ?? null
  const detail = useApi(sel ? () => api.supplierRisk(sel, week) : null, [sel, week])
  const trend = useApi(sel ? () => api.trend(sel, week) : null, [sel, week])
  const h = `h${horizon}`

  return (
    <div className="grid gap-4 xl:grid-cols-[minmax(0,1fr)_440px]">
      <Card tour="risk-table"
        title="Supplier disruption risk"
        subtitle={risk.data ? `${risk.data.model} · week ${week} (${risk.data.snapshot_date}) · uses only snapshots up to this week` : undefined}
        kind="prediction"
        actions={
          <>
            <Select label="Horizon" value={horizon} onChange={setHorizon} options={[1, 2, 3].map((x) => ({ value: x, label: `${x} week${x > 1 ? 's' : ''}` }))} />
            <input value={query} onChange={(e) => setQuery(e.target.value.toUpperCase())} placeholder="Supplier ID" aria-label="Search supplier"
              className="w-32 rounded border border-line px-2 py-1 text-xs" />
            <label className="flex items-center gap-1.5 text-xs text-ink-2">
              <input type="checkbox" checked={flaggedOnly} onChange={(e) => setFlaggedOnly(e.target.checked)} /> Flagged only
            </label>
          </>
        }
      >
        <Async state={risk} isEmpty={(d) => d.rows.length === 0}>
          {(d) => {
            const rows = d.rows.filter((r) => r.supplier_id.includes(query) && (!flaggedOnly || r.flag[h]))
            const max = d.rows[0]?.risk[h] ?? 1
            return (
              <>
                <p className="mb-3 text-xs text-ink-2">
                  Probability that a <strong className="font-medium text-ink">new</strong> disruption starts within the next {horizon} week{horizon > 1 ? 's' : ''}. Alert threshold
                  {' '}{d.thresholds[h].toFixed(3)} was chosen on the validation period (max F1). {d.meaning}
                </p>
                {rows.length === 0 ? <p className="py-6 text-center text-sm text-ink-2">No supplier matches the filter.</p> : (
                  <div className="max-h-[620px] overflow-y-auto">
                    <Table>
                      <thead className="sticky top-0 bg-surface"><tr>
                        <th>Rank</th><th>Supplier</th><th className="w-48">P(start ≤ {horizon} wk)</th>
                        {d.horizons.filter((x) => x !== horizon).map((x) => <th key={x}>≤ {x} wk</th>)}
                        <th title="Platt scaling fitted on validation weeks: same ranking, values closer to observed rates">Calibrated</th>
                        <th>Alert</th><th>Exposure (units/wk)</th><th>Alternatives</th><th />
                      </tr></thead>
                      <tbody>
                        {rows.map((r) => (
                          <tr key={r.supplier_id} onClick={() => setSelected(r.supplier_id)}
                            className={`cursor-pointer transition-colors duration-150 hover:bg-raised ${r.supplier_id === sel ? 'bg-raised shadow-[inset_2px_0_0_#ff6b1a]' : ''}`}>
                            <td>{r.rank}</td>
                            <td className="font-medium">{r.supplier_id}</td>
                            <td><div className="flex items-center gap-2"><span className="w-10">{r.risk[h].toFixed(3)}</span><Bar value={r.risk[h]} max={max} /></div></td>
                            {d.horizons.filter((x) => x !== horizon).map((x) => <td key={x} className="text-ink-2">{r.risk[`h${x}`].toFixed(3)}</td>)}
                            <td className="text-ink-2">{r.calibrated ? `${(r.calibrated[h] * 100).toFixed(1)}%` : '—'}</td>
                            <td>{r.flag[h] ? <span className="inline-flex items-center gap-1.5 text-ink"><span aria-hidden className="text-[10px] text-accent">▲</span>Flag</span> : <span className="text-ink-2">—</span>}</td>
                            <td>{fmt(expMap.get(r.supplier_id)?.demand_exposure_units)}</td>
                            <td>{expMap.get(r.supplier_id)?.n_alternatives ?? '—'}</td>
                            <td><button onClick={(e) => { e.stopPropagation(); onSimulate(r.supplier_id) }} className="text-ink-2 underline decoration-ink-3/40 underline-offset-4 transition-colors duration-150 hover:text-ink">Simulate</button></td>
                          </tr>
                        ))}
                      </tbody>
                    </Table>
                  </div>
                )}
                <p className="mt-2 text-xs text-ink-2">{rows.length} of {d.rows.length} suppliers · flagged: {d.rows.filter((r) => r.flag[h]).length}</p>
              </>
            )
          }}
        </Async>
      </Card>

      <div className="space-y-4">
        <Card tour="risk-trend" title={sel ? `${sel} — risk trend` : 'Risk trend'} subtitle={`Each point is a forecast made with data up to that week (horizon ${horizon} wk)`} kind="prediction"
          actions={sel && <button onClick={() => onSimulate(sel)} className="rounded-lg bg-ink px-3 py-1.5 text-xs font-medium text-page transition-colors duration-150 hover:bg-white">Simulate disruption</button>}>
          <Async state={trend} isEmpty={(t) => t.points.length === 0} empty="Select a supplier">
            {(t) => (
              <>
                <div className="h-56">
                  <ResponsiveContainer>
                    <LineChart data={t.points.map((p) => ({ week: p.week, risk: p.risk[h], rank: p.rank_among_suppliers }))} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                      <CartesianGrid stroke={GRID} vertical={false} />
                      <XAxis dataKey="week" tick={TICK} stroke={AXIS} tickFormatter={(w) => `W${w}`} />
                      <YAxis tick={TICK} stroke={AXIS} domain={['auto', 'auto']} tickFormatter={(v) => v.toFixed(2)} />
                      {risk.data && <ReferenceLine y={risk.data.thresholds[h]} stroke="#dc3c3d" strokeDasharray="4 3" label={{ value: 'alert threshold', fontSize: 10, fill: INK3, position: 'insideTopRight' }} />}
                      <Tooltip formatter={(v, n, item) => (n === 'risk' ? [`${Number(v).toFixed(3)} (rank ${item.payload.rank})`, `P(start ≤ ${horizon} wk)`] : [v, n])}
                        labelFormatter={(w) => `Week ${w}`} {...TOOLTIP} />
                      <Line dataKey="risk" stroke={ACCENT} strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
                    </LineChart>
                  </ResponsiveContainer>
                </div>
                <p className="mt-1 text-xs text-ink-2">Rank at week {week}: <strong className="font-medium text-ink">#{t.points.at(-1)?.rank_among_suppliers}</strong> of {risk.data?.rows.length ?? '—'} (longest horizon).</p>
              </>
            )}
          </Async>
        </Card>

        <Card title="Observed signals (last 8 weeks)" subtitle="Inputs the model sees; no labels or future data" kind="observed">
          <Async state={detail} isEmpty={(d) => d.observed_history.length === 0} empty="Select a supplier">
            {(d) => (
              <Table>
                <thead><tr><th>Signal</th>{d.observed_history.map((r) => <th key={r.week as number}>W{r.week}</th>)}</tr></thead>
                <tbody>
                  {FEATURES.map(([k, label, dig]) => (
                    <tr key={k}><td className="text-ink-2">{label}</td>{d.observed_history.map((r) => <td key={r.week as number}>{fmt(r[k] as number, dig)}</td>)}</tr>
                  ))}
                </tbody>
              </Table>
            )}
          </Async>
        </Card>
      </div>
    </div>
  )
}
