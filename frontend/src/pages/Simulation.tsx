import { useCallback, useMemo, useState } from 'react'
import type { FormEvent } from 'react'
import { Bar as RBar, BarChart, CartesianGrid, Cell, Legend, Line, LineChart, ReferenceArea, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api, SCENARIOS } from '../api'
import type { Simulation, SimNode } from '../api'
import { NetworkGraph, TypeLegend } from '../components/NetworkGraph'
import type { Decoration } from '../components/NetworkGraph'
import { Async, Card, ErrorState, KindBadge, Loading, Select, Table, TypeBadge } from '../components/ui'
import { useApi } from '../hooks'
import { ACCENT, AXIS, GRID, INK3, NEUTRAL, RAMP_CSS, SCENARIO_STYLE, STATUS, TICK, TOOLTIP, fmt, pct, ramp } from '../theme'

const STOCKED = new Set(['factory', 'warehouse', 'distributor'])
const day = (v: unknown) => (v === null || v === undefined ? '—' : `day ${v}`)

export default function SimulationPage({ week, preset }: { week: number; preset: string | null }) {
  const [supplier, setSupplier] = useState(preset ?? '')
  const [severity, setSeverity] = useState(1)
  const [duration, setDuration] = useState('')
  const [horizon, setHorizon] = useState('')
  const [running, setRunning] = useState(false)
  const [runError, setRunError] = useState<Error | null>(null)
  const [result, setResult] = useState<Simulation | null>(null)
  const suppliers = useApi(() => api.analyticsNodes('supplier', 'demand_exposure_units', 1000), [])
  const history = useApi(() => api.simulations(15), [])

  const run = async (e: FormEvent) => {
    e.preventDefault()
    setRunning(true)
    setRunError(null)
    try {
      setResult(await api.simulate({
        supplier_id: supplier.trim().toUpperCase(), week, severity,
        duration_days: duration ? Number(duration) : undefined, horizon_days: horizon ? Number(horizon) : undefined,
      }))
      history.reload()
    } catch (err) {
      setRunError(err as Error)
    } finally {
      setRunning(false)
    }
  }
  const open = async (id: number) => {
    setRunning(true)
    setRunError(null)
    try {
      const r = await api.simulation(id)
      setResult(r)
      // fill the form with the stored run's inputs, so it can be re-run or tweaked (note.md item 36)
      setSupplier(r.inputs.supplier_id)
      setSeverity(r.inputs.severity)
      setDuration(String(r.inputs.duration_days))
      setHorizon(String(r.inputs.horizon_days))
    } catch (err) { setRunError(err as Error) } finally { setRunning(false) }
  }

  return (
    <div className="grid gap-4 xl:grid-cols-[320px_minmax(0,1fr)]">
      <div className="space-y-4">
        <Card tour="sim-form" title="Disruption scenario" kind="simulation">
          <form onSubmit={run} className="space-y-3 text-xs">
            <label className="block">
              <span className="text-ink-2">Supplier</span>
              <input list="supplier-ids" required pattern="SUP_\d{4}" value={supplier} onChange={(e) => setSupplier(e.target.value.toUpperCase())}
                placeholder="SUP_0028" className="mt-1 w-full rounded border border-line px-2 py-1.5 text-sm" />
              <datalist id="supplier-ids">
                {suppliers.data?.map((s) => <option key={s.node_id} value={s.node_id}>{`exposure ${fmt(s.demand_exposure_units)} units/wk`}</option>)}
              </datalist>
            </label>
            <label className="block">
              <span className="flex justify-between text-ink-2"><span>Capacity lost</span><span className="num font-medium text-ink">{pct(severity)} {severity === 1 ? '(complete)' : '(partial)'}</span></span>
              <input type="range" min={0.05} max={1} step={0.05} value={severity} onChange={(e) => setSeverity(Number(e.target.value))} className="mt-1 w-full accent-[#ff6b1a]" />
            </label>
            <div className="grid grid-cols-2 gap-2">
              <label className="block"><span className="text-ink-2">Duration (days)</span>
                <input type="number" min={1} max={365} value={duration} onChange={(e) => setDuration(e.target.value)} placeholder="config default"
                  className="mt-1 w-full rounded border border-line px-2 py-1.5 text-sm" /></label>
              <label className="block"><span className="text-ink-2">Horizon (days)</span>
                <input type="number" min={1} max={365} value={horizon} onChange={(e) => setHorizon(e.target.value)} placeholder="config default"
                  className="mt-1 w-full rounded border border-line px-2 py-1.5 text-sm" /></label>
            </div>
            <p className="text-ink-2">Starts from the end of snapshot week <strong className="font-medium text-ink">{week}</strong> (header selector).</p>
            <button disabled={running || !supplier} className="w-full rounded-lg bg-ink px-3 py-2 text-sm font-medium text-page transition-colors duration-150 hover:bg-white disabled:opacity-40">
              {running ? 'Running' : 'Run simulation'}
            </button>
          </form>
          {suppliers.error && <p className="mt-2 text-xs text-[#eb6263]">Supplier list unavailable: {suppliers.error.message}</p>}
        </Card>

        <Card tour="sim-runs" title="Recent runs" subtitle="Stored in the database">
          <Async state={history} isEmpty={(h) => h.length === 0} empty="No simulations yet">
            {(h) => (
              <ul className="space-y-1 text-xs">
                {h.map((r) => (
                  <li key={r.id}>
                    <button onClick={() => open(r.id)} className={`flex w-full items-center justify-between gap-2 rounded px-2 py-1.5 text-left transition-colors duration-150 hover:bg-raised ${result?.id === r.id ? 'bg-raised shadow-[inset_2px_0_0_#ff6b1a]' : ''}`}>
                      <span><strong className="font-medium text-ink">{r.supplier_id}</strong> <span className="text-ink-2">W{r.week} · {pct(r.severity)} · {r.duration_days}d</span></span>
                      <span className="num text-ink-2">+{fmt(r.impact_facility_unserved_units)} u</span>
                    </button>
                  </li>
                ))}
              </ul>
            )}
          </Async>
        </Card>
      </div>

      <div className="min-w-0 space-y-4">
        {runError && <ErrorState error={runError} title="Simulation was not run" />}
        {running && !result && <Card><Loading label="Simulating" /></Card>}
        {!result && !running && !runError && (
          <Card><div className="py-10 text-center text-sm text-ink-2">Choose a supplier and run a scenario, or open a stored run.<br />
            Tip: “Simulate” buttons on the risk and network pages pre-fill the supplier.</div></Card>
        )}
        {result && <Result key={result.id} sim={result} />}
      </div>
    </div>
  )
}

function Result({ sim }: { sim: Simulation }) {
  const det = sim.deterministic_simulation
  const s = det.summary
  const stocked = useMemo(() => det.nodes.filter((n) => STOCKED.has(n.node_type)).sort((a, b) => b.dependency_share - a.dependency_share), [det.nodes])
  const customers = useMemo(() => det.nodes.filter((n) => n.node_type === 'customer').sort((a, b) => b.exposure_units_per_week - a.exposure_units_per_week), [det.nodes])
  const [facility, setFacility] = useState(stocked[0]?.node_id ?? '')
  const down = useApi(() => api.downstream(sim.inputs.supplier_id), [sim.inputs.supplier_id])
  const byId = useMemo(() => new Map(det.nodes.map((n) => [n.node_id, n])), [det.nodes])

  const decorate = useCallback((id: string): Decoration => {
    const n = byId.get(id)
    if (!n) return { ring: ACCENT, sub: 'disrupted' }   // the supplier itself
    const hit = Number(n.unmet_units_disrupted) > 1e-6 || n.stockout_day_disrupted !== null
    return { fill: ramp(n.dependency_share), ring: hit ? STATUS.critical.color : undefined, sub: `${(n.dependency_share * 100).toFixed(0)}%` }
  }, [byId])

  const traj = det.inventory_trajectories
  const series = facility && traj.normal[facility]
    ? traj.normal[facility].map((_, d) => ({ day: d, normal: traj.normal[facility][d], disrupted: traj.disrupted[facility][d], mitigated: traj.mitigated[facility][d] }))
    : []
  const rows: [string, (x: (typeof s)['normal']) => string][] = [
    ['Facility orders unserved (units)', (x) => fmt(x.facility_unserved_units_reachable, 1)],
    ['Customer demand unmet (units)', (x) => fmt(x.customer_unmet_units, 1)],
    ['Customer service level', (x) => pct(x.customer_service_level, 2)],
    ['Customers with unmet demand', (x) => String(x.customers_with_unmet_demand_reachable)],
    ['Facilities stocking out', (x) => String(x.stocked_nodes_stocking_out_reachable)],
    ['First stockout', (x) => day(x.first_stockout_day_reachable)],
  ]
  const used = det.alternatives.filter((a) => a.allocated_units_per_week > 0)
  const lost = Object.values(Object.fromEntries(det.alternatives.map((a) => [a.factory_id, a.lost_units_per_week]))).reduce((a, b) => a + b, 0)

  return (
    <>
      <Card title={`Run #${sim.id}: ${sim.inputs.supplier_id} loses ${pct(sim.inputs.severity)} of capacity for ${sim.inputs.duration_days} days`}
        subtitle={`From week ${sim.inputs.week} · ${sim.inputs.horizon_days}-day horizon · ${new Date(sim.created_at).toLocaleString()}`} kind="simulation">
        <div className="grid gap-4 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.3fr)]">
          <dl className="num grid grid-cols-2 gap-x-4 gap-y-1.5 text-xs">
            <dt className="text-ink-2">Normal demand</dt><dd className="text-right">{fmt(det.supplier.demand_units_per_week)} units/wk</dd>
            <dt className="text-ink-2">Capacity</dt><dd className="text-right">{fmt(det.supplier.capacity_units_per_week)} → {fmt(det.supplier.capacity_during_disruption_units_per_week)} units/wk</dd>
            <dt className="text-ink-2">Utilisation (normal)</dt><dd className="text-right">{pct(det.supplier.utilisation_normal)}</dd>
            <dt className="text-ink-2">Share of its supply lost</dt><dd className="text-right font-medium">{pct(det.supplier.supply_lost_share)}</dd>
            {Object.entries(det.reachable_downstream).map(([t, ids]) => (
              <div key={t} className="contents"><dt className="text-ink-2">Reachable {t === 'factory' ? 'factories' : `${t}s`}</dt><dd className="text-right">{ids.length}</dd></div>
            ))}
          </dl>
          <Table>
            <thead><tr><th>Outcome over horizon</th>{SCENARIOS.map((sc) => <th key={sc}>{SCENARIO_STYLE[sc].label}</th>)}</tr></thead>
            <tbody>{rows.map(([label, f], i) => <tr key={label}><td className="text-ink-2">{label}</td>{SCENARIOS.map((sc) => <td key={sc} className={sc === 'disrupted' && i === 0 ? 'lcd text-sm text-accent' : ''}>{f(s[sc])}</td>)}</tr>)}</tbody>
          </Table>
        </div>
      </Card>

      <div className="grid gap-4 2xl:grid-cols-2">
        <Card title="Inventory trajectory" subtitle="On-hand units per day in each scenario; shaded = disruption period" kind="simulation"
          actions={stocked.length > 0 && <Select label="Facility" value={facility} onChange={setFacility}
            options={stocked.map((n) => ({ value: n.node_id, label: `${n.node_id} (${(n.dependency_share * 100).toFixed(0)}% dependent)` }))} />}>
          {series.length === 0 ? <p className="py-8 text-center text-sm text-ink-2">No facility is downstream of this supplier.</p> : (
            <div className="h-72">
              <ResponsiveContainer>
                <LineChart data={series} margin={{ top: 8, right: 12, bottom: 0, left: 0 }}>
                  <CartesianGrid stroke={GRID} vertical={false} />
                  <ReferenceArea x1={0} x2={sim.inputs.duration_days} fill="#dc3c3d" fillOpacity={0.08} />
                  <XAxis dataKey="day" type="number" domain={[0, sim.inputs.horizon_days]} tick={TICK} stroke={AXIS} label={{ value: 'days after snapshot', position: 'insideBottomRight', offset: -2, fontSize: 11, fill: INK3 }} />
                  <YAxis tick={TICK} stroke={AXIS} tickFormatter={(v) => fmt(v)} />
                  <Tooltip {...TOOLTIP} labelFormatter={(d) => `Day ${d}`} formatter={(v, n) => [`${fmt(Number(v))} units`, SCENARIO_STYLE[n as keyof typeof SCENARIO_STYLE].label]} />
                  <Legend formatter={(n) => SCENARIO_STYLE[n as keyof typeof SCENARIO_STYLE].label} wrapperStyle={{ fontSize: 12 }} />
                  {SCENARIOS.map((sc) => <Line key={sc} dataKey={sc} stroke={SCENARIO_STYLE[sc].color} strokeDasharray={SCENARIO_STYLE[sc].dash} strokeWidth={2} dot={false} isAnimationActive={false} />)}
                </LineChart>
              </ResponsiveContainer>
            </div>
          )}
        </Card>

        <Card title="Affected customers" subtitle="Weekly customer demand that depends on the disrupted supplier (top 15)" kind="simulation">
          {customers.length === 0 ? <p className="py-8 text-center text-sm text-ink-2">No customers are reachable.</p> : (
            <>
              <div style={{ height: Math.min(15, customers.length) * 22 + 30 }}>
                <ResponsiveContainer>
                  <BarChart data={customers.slice(0, 15)} layout="vertical" margin={{ top: 0, right: 24, bottom: 0, left: 8 }} barCategoryGap={2}>
                    <CartesianGrid stroke={GRID} horizontal={false} />
                    <XAxis type="number" tick={TICK} stroke={AXIS} />
                    <YAxis type="category" dataKey="node_id" width={72} tick={TICK} stroke={AXIS} />
                    <Tooltip {...TOOLTIP} formatter={(v, _n, item) => {
                      const c = item.payload as SimNode
                      return [`${fmt(Number(v), 1)} units/wk (${(c.dependency_share * 100).toFixed(1)}% of its supply) · unmet if disrupted: ${fmt(Number(c.unmet_units_disrupted), 1)}`, 'exposure']
                    }} />
                    <RBar dataKey="exposure_units_per_week" radius={[0, 4, 4, 0]} isAnimationActive={false}>
                      {customers.slice(0, 15).map((c) => <Cell key={c.node_id} fill={Number(c.unmet_units_disrupted) > 1e-6 ? STATUS.critical.color : NEUTRAL} />)}
                    </RBar>
                  </BarChart>
                </ResponsiveContainer>
              </div>
              <p className="mt-2 text-xs text-ink-2">
                {customers.length} customers reachable · {s.disrupted.customers_with_unmet_demand_reachable} lose deliveries in the disrupted scenario
                {' '}(<span style={{ color: STATUS.critical.color }}>■</span> red bar), {s.mitigated.customers_with_unmet_demand_reachable} with alternatives.
              </p>
            </>
          )}
        </Card>
      </div>

      <Card title="Downstream impact map" subtitle="Shade = share of the node's supply from the disrupted supplier; red ring = stocks out or loses deliveries (disrupted scenario)" kind="simulation">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <TypeLegend />
          <div className="flex items-center gap-1.5 text-xs text-ink-2">0%<span className="h-1.5 w-24 rounded-full" style={{ background: RAMP_CSS }} />100% dependent</div>
        </div>
        <Async state={down} isEmpty={(d) => d.nodes.length === 0}>
          {(d) => <NetworkGraph nodes={d.nodes} edges={d.edges} decorate={decorate} height={460} />}
        </Async>
      </Card>

      <Card title="Facility impact" subtitle="Dependency, stock, consumption and estimated days to stockout" kind="simulation">
        <div className="max-h-[420px] overflow-y-auto">
          <Table>
            <thead className="sticky top-0 bg-surface"><tr>
              <th>Facility</th><th>Type</th><th>Dependency</th><th>Exposure (u/wk)</th><th>On hand</th><th>Daily use</th><th>Days of cover</th>
              <th title="stock ÷ lost daily supply, as if the loss hit at once">Est. days to stockout</th>
              <th>Stockout (disrupted)</th><th>Unserved (disrupted)</th><th>Stockout (mitigated)</th><th>Unserved (mitigated)</th>
            </tr></thead>
            <tbody>
              {stocked.map((n) => (
                <tr key={n.node_id}>
                  <td className="font-medium">{n.node_id}</td><td><TypeBadge type={n.node_type} /></td>
                  <td>{pct(n.dependency_share, 1)}</td><td>{fmt(n.exposure_units_per_week, 1)}</td><td>{fmt(n.on_hand_units)}</td>
                  <td>{fmt(n.daily_consumption_units, 1)}</td><td>{fmt(n.static_days_of_cover, 1)}</td><td>{fmt(n.analytic_days_to_stockout, 1)}</td>
                  <td className={n.stockout_day_disrupted !== null ? 'font-medium text-[#eb6263]' : ''}>{day(n.stockout_day_disrupted)}</td>
                  <td>{fmt(Number(n.unmet_units_disrupted), 1)}</td><td>{day(n.stockout_day_mitigated)}</td><td>{fmt(Number(n.unmet_units_mitigated), 1)}</td>
                </tr>
              ))}
            </tbody>
          </Table>
        </div>
      </Card>

      <Card title="Alternative suppliers" subtitle={`${used.length} used · ${fmt(used.reduce((a, b) => a + b.allocated_units_per_week, 0))} of ${fmt(lost)} lost units/week re-sourced · score = 40% coverage, 25% compatibility, 20% lead time, 15% cost`} kind="simulation">
        {det.alternatives.length === 0 ? <p className="py-6 text-center text-sm text-ink-2">No candidates: the supplier has no registered alternatives and its factories have no other suppliers.</p> : (
          <div className="max-h-[420px] overflow-y-auto">
            <Table>
              <thead className="sticky top-0 bg-surface"><tr>
                <th>Factory</th><th>Candidate</th><th>Compatibility</th><th>Spare capacity (u/wk)</th><th>Lead time (d)</th>
                <th title="assumed relative landed-cost index; the data has no prices">Cost vs primary*</th><th>Score</th><th>Allocated (u/wk)</th>
              </tr></thead>
              <tbody>
                {det.alternatives.map((a) => (
                  <tr key={a.factory_id + a.candidate_id} className={a.allocated_units_per_week > 0 ? '' : 'text-ink-2'}>
                    <td>{a.factory_id}</td><td className="font-medium">{a.candidate_id}{a.disrupted_at_week && <span className="ml-1 text-[#eb6263]">(disrupted)</span>}</td>
                    <td>{a.compatibility.replaceAll('_', ' ')}</td><td>{fmt(a.spare_capacity_units_per_week, 1)}</td><td>{fmt(a.lead_time_days, 1)}</td>
                    <td>{a.cost_vs_primary.toFixed(2)}×</td><td>{a.score.toFixed(2)}</td><td className="font-medium">{fmt(a.allocated_units_per_week, 1)}</td>
                  </tr>
                ))}
              </tbody>
            </Table>
          </div>
        )}
        <p className="mt-2 text-xs text-ink-2">* Cost is an assumed index (cross-region premium, holding cost over lead time, defect rate); the synthetic data contains no prices</p>
      </Card>

      <section className="rounded-xl border border-dashed border-axis bg-surface p-5">
        <div className="flex flex-wrap items-center gap-3">
          <h2 className="lcd text-[15px] text-ink">Separate question: how likely is this disruption</h2><KindBadge kind="prediction" />
        </div>
        {sim.gnn_prediction.available ? (
          <div className="mt-4 grid gap-6 text-xs md:grid-cols-[auto_1fr]">
            <div className="num flex gap-8">
              {Object.entries(sim.gnn_prediction.risk ?? {}).map(([h, v]) => (
                <div key={h}><div className="text-ink-2">P(start ≤ {h.slice(1)} wk)</div><div className="lcd mt-2 text-2xl text-ink">{v.toFixed(3)}</div></div>
              ))}
              <div><div className="text-ink-2">Rank</div><div className="lcd mt-2 text-2xl text-ink">#{sim.gnn_prediction.rank_among_suppliers}<span className="text-xs font-normal text-ink-2"> / {sim.gnn_prediction.n_suppliers}</span></div></div>
            </div>
            <p className="text-ink-2">{sim.gnn_prediction.model} at week {sim.gnn_prediction.week}. {sim.gnn_prediction.meaning} The simulation above assumes the disruption happens and does not use this number.</p>
          </div>
        ) : <p className="mt-2 text-xs text-ink-2">GNN prediction unavailable: {sim.gnn_prediction.reason}</p>}
      </section>

      <details className="rounded-xl border border-line bg-surface px-5 py-4 text-xs">
        <summary className="cursor-pointer text-ink-2 transition-colors duration-150 hover:text-ink">Simulation assumptions ({det.assumptions.length})</summary>
        <ul className="mt-2 list-disc space-y-1 pl-5 text-ink-2">{det.assumptions.map((a) => <li key={a}>{a}</li>)}</ul>
      </details>
    </>
  )
}
