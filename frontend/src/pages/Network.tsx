import { useCallback, useMemo, useState } from 'react'
import { api } from '../api'
import type { NodeType } from '../api'
import { NetworkGraph, TypeLegend } from '../components/NetworkGraph'
import type { Decoration } from '../components/NetworkGraph'
import { Async, Card, Select, Table, TypeBadge } from '../components/ui'
import { useApi } from '../hooks'
import { RAMP_CSS, fmt, ramp } from '../theme'

type Overlay = 'none' | 'risk' | 'exposure'

export default function NetworkPage({ week, onSimulate }: { week: number; onSimulate: (s: string) => void }) {
  const [alts, setAlts] = useState(false)
  const [overlay, setOverlay] = useState<Overlay>('risk')
  const [selected, setSelected] = useState<string | null>(null)
  const net = useApi(() => api.network(alts), [alts])
  const risk = useApi(overlay === 'risk' ? () => api.risk(week) : null, [overlay, week])
  const detail = useApi(selected ? () => api.node(selected) : null, [selected])
  const down = useApi(selected && !selected.startsWith('CUS') ? () => api.downstream(selected) : null, [selected])

  const reach = useMemo(() => (down.data ? new Set(down.data.nodes.map((n) => n.id)) : null), [down.data])
  const hotEdges = useMemo(() => (down.data ? new Set(down.data.edges.map((e) => `${e.source}>${e.target}`)) : undefined), [down.data])
  const rank = useMemo(() => new Map(risk.data?.rows.map((r) => [r.supplier_id, r.rank]) ?? []), [risk.data])
  const maxExp = useMemo(() => Math.max(1, ...(net.data?.nodes.map((n) => n.demand_exposure_units) ?? [1])), [net.data])
  const exposure = useMemo(() => new Map(net.data?.nodes.map((n) => [n.id, n.demand_exposure_units]) ?? []), [net.data])

  const decorate = useCallback((id: string): Decoration => {
    const d: Decoration = {}
    if (overlay === 'risk' && rank.has(id)) {
      const r = rank.get(id)!
      d.fill = ramp(1 - (r - 1) / rank.size)
      d.sub = `#${r}`
    } else if (overlay === 'exposure' && exposure.has(id)) {
      d.fill = ramp(Math.sqrt((exposure.get(id) ?? 0) / maxExp))
      d.sub = fmt(exposure.get(id))
    }
    if (reach && !reach.has(id)) d.dim = true
    return d
  }, [overlay, rank, exposure, maxExp, reach])

  return (
    <div className="grid gap-4 xl:grid-cols-[1fr_360px]">
      <Card tour="network-graph"
        title="Supply network"
        subtitle="Suppliers → factories → warehouses → distributors → customers. Click a node to trace everything downstream."
        kind={overlay === 'risk' ? 'prediction' : 'structure'}
        actions={
          <>
            <Select<Overlay> label="Shade by" value={overlay} onChange={setOverlay} options={[
              { value: 'risk', label: `GNN risk rank (week ${week})` }, { value: 'exposure', label: 'Demand exposure' }, { value: 'none', label: 'Nothing' }]} />
            <label className="flex items-center gap-1.5 text-xs text-ink-2">
              <input type="checkbox" checked={alts} onChange={(e) => setAlts(e.target.checked)} /> Alternative-supplier links
            </label>
          </>
        }
      >
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <TypeLegend />
          {overlay !== 'none' && (
            <div className="flex items-center gap-1.5 text-xs text-ink-2">
              {overlay === 'risk' ? 'lower rank' : 'low'}
              <span className="h-1.5 w-24 rounded-full" style={{ background: RAMP_CSS }} />
              {overlay === 'risk' ? 'higher rank (suppliers only)' : 'high (√ scale)'}
            </div>
          )}
        </div>
        <Async state={net} isEmpty={(d) => d.nodes.length === 0} empty="The network is empty">
          {(d) => <NetworkGraph nodes={d.nodes} edges={d.edges} decorate={decorate} selected={selected} onSelect={setSelected} highlightEdges={hotEdges} height={640} />}
        </Async>
        {risk.error && overlay === 'risk' && <p className="mt-2 text-xs text-[#eb6263]">Risk overlay unavailable: {risk.error.message}</p>}
      </Card>

      <Card title={selected ?? 'Node details'} subtitle={selected ? undefined : 'Select a node in the graph'}>
        {!selected ? (
          <p className="text-sm text-ink-2">Click any supplier, factory, warehouse, distributor or customer to see its attributes, structural metrics and its downstream reach.</p>
        ) : (
          <Async state={detail}>
            {(n) => (
              <div className="space-y-4 text-xs">
                <div className="flex items-center justify-between">
                  <TypeBadge type={n.node_type as NodeType} />
                  {n.node_type === 'supplier' && (
                    <button onClick={() => onSimulate(n.node_id)} className="rounded-lg bg-ink px-3 py-1.5 text-xs font-medium text-page transition-colors duration-150 hover:bg-white">
                      Simulate disruption
                    </button>
                  )}
                </div>
                <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
                  {Object.entries(n.attributes).filter(([k]) => k !== 'region_code').map(([k, v]) => (
                    <div key={k} className="contents"><dt className="text-ink-2">{k.replaceAll('_', ' ')}</dt><dd className="num text-right">{typeof v === 'number' ? fmt(v, 2) : v}</dd></div>
                  ))}
                </dl>
                <div>
                  <div className="mb-1 font-medium">Network analytics</div>
                  <dl className="grid grid-cols-2 gap-x-3 gap-y-1">
                    {(['demand_exposure_units', 'downstream_customers', 'customers_cut_if_removed', 'betweenness', 'n_alternatives'] as const).map((k) => (
                      <div key={k} className="contents"><dt className="text-ink-2">{k.replaceAll('_', ' ')}</dt>
                        <dd className="num text-right">{k === 'betweenness' ? fmt(n.analytics[k], 4) : fmt(n.analytics[k] as number)}</dd></div>
                    ))}
                  </dl>
                </div>
                {overlay === 'risk' && rank.has(n.node_id) && (
                  <p>GNN risk rank in week {week}: <strong className="font-medium text-ink">#{rank.get(n.node_id)}</strong> of {rank.size}</p>
                )}
                {reach && <p className="text-ink-2">Downstream reach: {reach.size - 1} nodes highlighted in the graph.</p>}
                <div>
                  <div className="mb-1 font-medium">Supplied by ({n.upstream.length})</div>
                  <Table>
                    <tbody>{n.upstream.map((u) => (
                      <tr key={u.src_id + u.relation}><td>{u.src_id}</td><td className="text-ink-2">{u.relation.replaceAll('_', ' ')}</td><td>{u.share === null ? '' : `${(u.share * 100).toFixed(0)}%`}</td></tr>
                    ))}</tbody>
                  </Table>
                </div>
              </div>
            )}
          </Async>
        )}
      </Card>
    </div>
  )
}
