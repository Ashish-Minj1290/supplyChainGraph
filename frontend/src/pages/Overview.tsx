import type { ReactNode } from 'react'
import type { Tab } from '../App'
import { api } from '../api'
import { Async, Bar, Card, StatusBadge, Table, TypeBadge } from '../components/ui'
import { useApi } from '../hooks'
import { fmt } from '../theme'

export default function OverviewPage({ week, go, onSimulate }: { week: number; go: (t: Tab) => void; onSimulate: (s: string) => void }) {
  const summary = useApi(api.graphSummary, [])
  const analytics = useApi(api.analyticsSummary, [])
  const risk = useApi(() => api.risk(week), [week])
  const inv = useApi(() => api.inventory(week, undefined, 8), [week])

  const H = risk.data ? Math.max(...risk.data.horizons) : 3
  const flagged = risk.data?.rows.filter((r) => r.flag[`h${H}`]).length
  const tile = (label: string, value: ReactNode, hint: ReactNode, onClick?: () => void, key = false) => (
    <button data-tour={key ? 'kpi-flagged' : undefined} onClick={onClick} disabled={!onClick}
      className={`rounded-xl border border-line bg-surface px-5 py-4 text-left transition-colors duration-150 enabled:hover:bg-raised last:col-span-2 md:last:col-span-1 ${key ? 'col-span-2' : ''}`}>
      <div className="text-xs text-ink-2">{label}</div>
      <div className={`lcd mt-3 leading-none ${key ? 'text-5xl text-accent' : 'text-[32px] text-ink'}`}>{value ?? '—'}</div>
      <div className="mt-2 text-xs text-ink-3">{hint}</div>
    </button>
  )

  return (
    <div className="space-y-4">
      <div className="grid grid-cols-2 gap-4 md:grid-cols-4 xl:grid-cols-7">
        {tile('Suppliers flagged by GNN', flagged, `of ${risk.data?.rows.length ?? "—"}, risk ≥ validation threshold, ${H}-week horizon`, () => go('risk'), true)}
        {tile('Network nodes', summary.data && Object.values(summary.data.node_counts).reduce((a, b) => a + b, 0),
          summary.data ? `${summary.data.node_counts.supplier} suppliers · ${summary.data.weeks} weekly snapshots` : 'Loading', () => go('network'))}
        {tile('Facilities on watch', inv.data && (inv.data.counts.watch ?? 0), `≤ 14 days of cover, week ${week}`, () => go('inventory'))}
        {tile('Facilities critical', inv.data && (inv.data.counts.critical ?? 0), '≤ 7 days of cover', () => go('inventory'))}
        {tile('Single points of failure', analytics.data?.single_points_of_failure, 'nodes whose loss cuts off a customer')}
        {tile('Suppliers without alternative', analytics.data?.suppliers_without_alternative, 'no registered substitute')}
      </div>

      <div className="grid gap-4 lg:grid-cols-3">
        <Card tour="top-risk" title="Highest predicted disruption risk" subtitle={risk.data ? `Week ${week} · ${risk.data.model}` : undefined} kind="prediction"
          actions={<button onClick={() => go('risk')} className="text-xs text-ink-2 underline decoration-ink-3/40 underline-offset-4 transition-colors duration-150 hover:text-ink">All suppliers →</button>}>
          <Async state={risk} isEmpty={(d) => d.rows.length === 0}>
            {(d) => {
              const top = d.rows.slice(0, 8)
              const max = top[0]?.risk[`h${H}`] ?? 1
              return (
                <Table>
                  <thead><tr><th>#</th><th>Supplier</th><th>P(start ≤ {H} wk)</th><th /></tr></thead>
                  <tbody>
                    {top.map((r) => (
                      <tr key={r.supplier_id}>
                        <td>{r.rank}</td>
                        <td className="font-medium">{r.supplier_id}</td>
                        <td><div className="flex items-center gap-2"><span className="w-10">{r.risk[`h${H}`].toFixed(3)}</span><Bar value={r.risk[`h${H}`]} max={max} /></div></td>
                        <td><button onClick={() => onSimulate(r.supplier_id)} className="text-ink-2 underline decoration-ink-3/40 underline-offset-4 transition-colors duration-150 hover:text-ink">Simulate</button></td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
              )
            }}
          </Async>
          <p className="mt-3 text-xs text-ink-2">Uncalibrated probabilities from a model with weak test skill (see Model evaluation) — use them as a ranking.</p>
        </Card>

        <Card title="Most critical suppliers by demand exposure" subtitle="Customer demand per week that flows through the supplier" kind="structure">
          <Async state={analytics}>
            {(d) => (
              <>
                <Table>
                  <thead><tr><th>Supplier</th><th>Exposure (units/wk)</th><th>Customers reached</th></tr></thead>
                  <tbody>
                    {d.top_supplier_exposure.map((r) => (
                      <tr key={r.node_id}>
                        <td className="font-medium">{r.node_id}</td>
                        <td>{fmt(r.demand_exposure_units)}</td>
                        <td>{r.downstream_customers}</td>
                      </tr>
                    ))}
                  </tbody>
                </Table>
                <div className="mt-4 text-xs font-medium text-ink-2">Largest single points of failure</div>
                <ul className="mt-1 space-y-1 text-xs">
                  {d.top_single_points_of_failure.map((r) => (
                    <li key={r.node_id} className="flex items-center justify-between gap-2">
                      <span className="flex items-center gap-2"><TypeBadge type={r.node_type} /><span className="font-medium">{r.node_id}</span></span>
                      <span className="num text-ink-2">{r.customers_cut_if_removed} customers cut off</span>
                    </li>
                  ))}
                </ul>
              </>
            )}
          </Async>
        </Card>

        <Card title="Lowest inventory cover" subtitle={`End of week ${week}`} kind="observed"
          actions={<button onClick={() => go('inventory')} className="text-xs text-ink-2 underline decoration-ink-3/40 underline-offset-4 transition-colors duration-150 hover:text-ink">All facilities →</button>}>
          <Async state={inv} isEmpty={(d) => d.rows.length === 0} empty="No facilities">
            {(d) => (
              <Table>
                <thead><tr><th>Facility</th><th>Days of cover</th><th>Status</th></tr></thead>
                <tbody>
                  {d.rows.map((r) => (
                    <tr key={r.entity_id}>
                      <td className="font-medium">{r.entity_id}</td>
                      <td>{fmt(r.days_of_cover, 1)}</td>
                      <td><StatusBadge status={r.status} /></td>
                    </tr>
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
