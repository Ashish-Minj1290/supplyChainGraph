import { Background, Controls, Handle, MiniMap, Position, ReactFlow } from '@xyflow/react'
import type { Edge, Node, NodeProps } from '@xyflow/react'
import '@xyflow/react/dist/style.css'
import { memo, useMemo } from 'react'
import { NODE_TYPES } from '../api'
import type { NetEdge, NodeType } from '../api'
import { ACCENT, MOON, TYPE_COLOR, TYPE_LABEL, onRamp } from '../theme'

export interface Decoration { ring?: string; fill?: string; dim?: boolean; sub?: string }
type EntityData = { label: string; type: NodeType; deco: Decoration; selected: boolean }
type EntityNode = Node<EntityData, 'entity'>

const COL = 260, SUBCOL = 170, ROW = 30

const Entity = memo(function Entity({ data }: NodeProps<EntityNode>) {
  const { label, type, deco, selected } = data
  return (
    <div
      title={`${TYPE_LABEL[type]} ${label}${deco.sub ? ` · ${deco.sub}` : ''}`}
      className="flex h-6 w-40 items-center overflow-hidden rounded-md border text-[11px] leading-none"
      style={{
        borderColor: selected ? ACCENT : deco.ring ?? 'rgba(236,233,225,0.12)',
        boxShadow: selected ? `0 0 0 2px ${ACCENT}` : deco.ring ? `0 0 0 2px ${deco.ring}` : undefined,
        opacity: deco.dim ? 0.25 : 1,
        background: deco.fill ?? '#16233b',
        color: onRamp(deco.fill),
      }}
    >
      <Handle type="target" position={Position.Left} className="!h-1 !w-1 !min-w-0 !border-0 !bg-transparent" />
      <span className="h-full w-1.5 shrink-0" style={{ background: TYPE_COLOR[type] }} />
      <span className="num truncate px-1.5">{label}</span>
      {deco.sub && <span className="num ml-auto truncate pr-1.5 opacity-70">{deco.sub}</span>}
      <Handle type="source" position={Position.Right} className="!h-1 !w-1 !min-w-0 !border-0 !bg-transparent" />
    </div>
  )
})
const nodeTypes = { entity: Entity }

/** Layered layout: one column per tier; rows ordered by the mean position of linked nodes (barycenter). */
function layout(nodes: { id: string; type: NodeType }[], edges: NetEdge[]) {
  const flow = edges.filter((e) => e.relation !== 'alternative_supplier_for')
  const parents = new Map<string, string[]>(), children = new Map<string, string[]>()
  for (const e of flow) {
    parents.set(e.target, [...(parents.get(e.target) ?? []), e.source])
    children.set(e.source, [...(children.get(e.source) ?? []), e.target])
  }
  const tiers = NODE_TYPES.map((t) => nodes.filter((n) => n.type === t).map((n) => n.id).sort())
  const pos = new Map<string, number>()
  const place = (ids: string[]) => ids.forEach((id, i) => pos.set(id, i))
  const bary = (ids: string[], links: Map<string, string[]>) => {
    const score = (id: string) => {
      const p = (links.get(id) ?? []).map((x) => pos.get(x)).filter((x): x is number => x !== undefined)
      return p.length ? p.reduce((a, b) => a + b, 0) / p.length : Infinity
    }
    return [...ids].sort((a, b) => score(a) - score(b) || a.localeCompare(b))
  }
  const firstWithNodes = tiers.findIndex((t) => t.length > 0)
  place(tiers[firstWithNodes] ?? [])
  for (let i = firstWithNodes + 1; i < tiers.length; i++) place((tiers[i] = bary(tiers[i], parents)))
  if (firstWithNodes === 0 && tiers[1].length) place((tiers[0] = bary(tiers[0], children)))
  // wrap tall tiers into sub-columns (kept in barycenter order) so fitView doesn't shrink everything
  const cap = Math.max(15, Math.ceil(Math.sqrt(nodes.length * 2)))
  const tallest = Math.min(cap, Math.max(...tiers.map((t) => t.length)))
  const xy = new Map<string, { x: number; y: number }>()
  let x = 0
  for (const ids of tiers) {
    if (!ids.length) continue
    const sub = Math.ceil(ids.length / cap), rows = Math.ceil(ids.length / sub)
    ids.forEach((id, i) => xy.set(id, { x: x + Math.floor(i / rows) * SUBCOL, y: ((i % rows) + (tallest - rows) / 2) * ROW }))
    x += (sub - 1) * SUBCOL + COL
  }
  return xy
}

export function NetworkGraph({ nodes, edges, decorate, selected, onSelect, highlightEdges, height = 560 }: {
  nodes: { id: string; type: NodeType }[]
  edges: NetEdge[]
  decorate?: (id: string) => Decoration
  selected?: string | null
  onSelect?: (id: string | null) => void
  highlightEdges?: Set<string>
  height?: number
}) {
  const xy = useMemo(() => layout(nodes, edges), [nodes, edges])
  const rfNodes: EntityNode[] = useMemo(() => nodes.map((n) => ({
    id: n.id, type: 'entity', position: xy.get(n.id) ?? { x: 0, y: 0 }, draggable: false,
    data: { label: n.id, type: n.type, deco: decorate?.(n.id) ?? {}, selected: n.id === selected },
  })), [nodes, xy, decorate, selected])
  const rfEdges: Edge[] = useMemo(() => edges.map((e, i) => {
    const key = `${e.source}>${e.target}`
    const hot = highlightEdges?.has(key)
    const alt = e.relation === 'alternative_supplier_for'
    return {
      id: e.edge_id ?? `${key}#${i}`, source: e.source, target: e.target, selectable: false,
      style: { stroke: hot ? MOON : alt ? '#9887ef' : 'rgba(236,233,225,0.16)', strokeWidth: hot ? 1.6 : 0.8,
               strokeDasharray: alt ? '4 3' : undefined, opacity: highlightEdges && !hot ? 0.25 : 1 },
    }
  }), [edges, highlightEdges])

  return (
    <div style={{ height }} className="w-full overflow-hidden rounded-lg border border-line bg-page">
      <ReactFlow
        nodes={rfNodes}
        edges={rfEdges}
        nodeTypes={nodeTypes}
        fitView
        minZoom={0.05}
        maxZoom={2}
        onlyRenderVisibleElements
        nodesConnectable={false}
        onNodeClick={(_, n) => onSelect?.(n.id === selected ? null : n.id)}
        onPaneClick={() => onSelect?.(null)}
      >
        <Background gap={24} color="rgba(236,233,225,0.08)" />
        <Controls showInteractive={false} />
        <MiniMap pannable zoomable nodeColor={(n) => TYPE_COLOR[(n.data as EntityData).type]} nodeStrokeWidth={0} maskColor="rgba(7,13,26,0.7)" />
      </ReactFlow>
    </div>
  )
}

export function TypeLegend() {
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 text-xs text-ink-2">
      {NODE_TYPES.map((t) => (
        <span key={t} className="inline-flex items-center gap-1.5">
          <span className="h-2 w-2 rounded-full" style={{ background: TYPE_COLOR[t] }} />
          {TYPE_LABEL[t]}
        </span>
      ))}
    </div>
  )
}
