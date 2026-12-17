import { useState } from 'react'
import { Bar as RBar, BarChart, CartesianGrid, Cell, Line, LineChart, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Async, Card, Select, Stat, StatusBadge, Table, TypeBadge } from '../components/ui'
import { useApi } from '../hooks'
import { AXIS, GRID, INK3, MOON, STATUS, TICK, TOOLTIP, fmt, pct } from '../theme'

type EntityFilter = '' | 'factory' | 'warehouse' | 'distributor'

export default function InventoryPage({ week }: { week: number }) {
  const [type, setType] = useState<EntityFilter>('')
  const [selected, setSelected] = useState<string | null>(null)
  const inv = useApi(() => api.inventory(week, type || undefined, 1000), [week, type])
  const sel = selected ?? inv.data?.rows[0]?.entity_id ?? null
  const hist = useApi(sel ? () => api.inventoryHistory(sel, week) : null, [sel, week])

  return (
    <div className="space-y-4">
      <Async state={inv}>
        {(d) => (
          <div className="grid grid-cols-2 gap-3 md:grid-cols-4">
            <Stat label="Facilities shown" value={d.rows.length} hint={`end of week ${week} (${d.snapshot_date})`} />
            {(['critical', 'watch', 'ok'] as const).map((s) => (
              <Stat key={s} label={STATUS[s].label} value={<span className="flex items-center gap-2"><span aria-hidden className="text-lg" style={{ color: STATUS[s].color }}>{STATUS[s].icon}</span>{d.counts[s] ?? 0}</span>}
                hint={s === 'critical' ? '≤ 7 days of cover' : s === 'watch' ? '7–14 days of cover' : '> 14 days of cover'} />
            ))}
          </div>
        )}
      </Async>

      <div className="grid gap-4 xl:grid-cols-2">
        <Card tour="inventory-chart" title="Inventory exposure — lowest days of cover" subtitle="Stock on hand ÷ recent average daily demand, if nothing more arrived" kind="observed"
          actions={<Select<EntityFilter> label="Type" value={type} onChange={(v) => { setType(v); setSelected(null) }}
            options={[{ value: '', label: 'All' }, { value: 'factory', label: 'Factories' }, { value: 'warehouse', label: 'Warehouses' }, { value: 'distributor', label: 'Distributors' }]} />}>
          <Async state={inv} isEmpty={(d) => d.rows.length === 0} empty="No facilities of this type">
            {(d) => {
              const rows = d.rows.slice(0, 20)
              return (
                <>
                  <div style={{ height: rows.length * 22 + 40 }}>
                    <ResponsiveContainer>
                      <BarChart data={rows} layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }} barCategoryGap={2}
                        onClick={(s) => s?.activeLabel && setSelected(String(s.activeLabel))}>
                        <CartesianGrid stroke={GRID} horizontal={false} />
                        <XAxis type="number" tick={TICK} stroke={AXIS} label={{ value: 'days of cover', position: 'insideBottomRight', offset: -2, fontSize: 11, fill: INK3 }} />
                        <YAxis type="category" dataKey="entity_id" width={70} tick={TICK} stroke={AXIS} />
                        <ReferenceLine x={7} stroke={STATUS.critical.color} strokeDasharray="4 3" />
                        <ReferenceLine x={14} stroke={STATUS.watch.color} strokeDasharray="4 3" />
                        <Tooltip {...TOOLTIP} cursor={{ fill: 'rgba(236,233,225,0.04)' }}
                          formatter={(v, _n, item) => [`${Number(v).toFixed(1)} days · ${STATUS[item.payload.status as keyof typeof STATUS].label} · ${fmt(item.payload.on_hand_end_units)} units on hand`, item.payload.entity_type]} />
                        <RBar dataKey="days_of_cover" radius={[0, 4, 4, 0]} isAnimationActive={false} cursor="pointer">
                          {rows.map((r) => <Cell key={r.entity_id} fill={STATUS[r.status].color} stroke={r.entity_id === sel ? MOON : undefined} strokeWidth={2} />)}
                        </RBar>
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <p className="mt-1 text-xs text-ink-2">Bar colour = status ({d.status_rule}); dashed lines at 7 and 14 days. Click a bar for its history.</p>
                </>
              )
            }}
          </Async>
        </Card>

        <Card title={sel ? `${sel} — days of cover over time` : 'History'} subtitle={`Weeks 0–${week}`} kind="observed">
          <Async state={hist} isEmpty={(h) => h.rows.length === 0} empty="Select a facility">
            {(h) => (
              <div className="h-72">
                <ResponsiveContainer>
                  <LineChart data={h.rows} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke={GRID} vertical={false} />
                    <XAxis dataKey="week" tick={TICK} stroke={AXIS} tickFormatter={(w) => `W${w}`} />
                    <YAxis tick={TICK} stroke={AXIS} />
                    <ReferenceLine y={7} stroke={STATUS.critical.color} strokeDasharray="4 3" />
                    <ReferenceLine y={14} stroke={STATUS.watch.color} strokeDasharray="4 3" />
                    <Tooltip {...TOOLTIP} labelFormatter={(w) => `Week ${w}`}
                      formatter={(v, _n, item) => [`${Number(v).toFixed(1)} days (fill rate ${pct(item.payload.fill_rate)})`, 'Days of cover']} />
                    <Line dataKey="days_of_cover" stroke={MOON} strokeWidth={2} dot={false} activeDot={{ r: 4 }} isAnimationActive={false} />
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </Async>
        </Card>
      </div>

      <Card title="All facilities" subtitle="Sorted by days of cover (lowest first)" kind="observed">
        <Async state={inv} isEmpty={(d) => d.rows.length === 0} empty="No facilities">
          {(d) => (
            <>
              <div className="max-h-[480px] overflow-y-auto">
                <Table>
                  <thead className="sticky top-0 bg-surface"><tr>
                    <th>Facility</th><th>Type</th><th>Status</th><th>On hand (units)</th><th>Avg daily demand</th><th>Days of cover</th><th>Fill rate (week)</th>
                    <th title={d.note}>Upstream risk percentile*</th>
                  </tr></thead>
                  <tbody>
                    {d.rows.map((r) => (
                      <tr key={r.entity_id} onClick={() => setSelected(r.entity_id)} className={`cursor-pointer transition-colors duration-150 hover:bg-raised ${r.entity_id === sel ? 'bg-raised shadow-[inset_2px_0_0_#ff6b1a]' : ''}`}>
                        <td className="font-medium">{r.entity_id}</td>
                        <td><TypeBadge type={r.entity_type} /></td>
                        <td><StatusBadge status={r.status} /></td>
                        <td>{fmt(r.on_hand_end_units)}</td>
                        <td>{fmt(r.avg_daily_demand_units, 1)}</td>
                        <td>{fmt(r.days_of_cover, 1)}</td>
                        <td>{pct(r.fill_rate, 1)}</td>
                        <td title={r.upstream_gnn_risk === null ? undefined : `raw ${r.upstream_gnn_risk.toFixed(3)}`}>{r.upstream_risk_percentile === null ? '—' : `${r.upstream_risk_percentile.toFixed(0)}th pct`}</td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              </div>
              <p className="mt-2 text-xs text-ink-2">* {d.note}.</p>
            </>
          )}
        </Async>
      </Card>
    </div>
  )
}
