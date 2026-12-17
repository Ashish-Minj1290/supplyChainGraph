import type { NodeType, Scenario } from './api'

// Tier hues: dark steps of the validated reference palette (orange slot skipped, it is the accent).
// Checked on the card surface #0f1a2e with the dataviz validator: all checks pass in this order.
export const TYPE_COLOR: Record<NodeType, string> = {
  supplier: '#338ced', factory: '#00a888', warehouse: '#d28e05', distributor: '#e24d8b', customer: '#9887ef',
}
export const TYPE_LABEL: Record<NodeType, string> = {
  supplier: 'Supplier', factory: 'Factory', warehouse: 'Warehouse', distributor: 'Distributor', customer: 'Customer',
}
export const TYPE_SHORT: Record<NodeType, string> = { supplier: 'SUP', factory: 'FAC', warehouse: 'WH', distributor: 'DIS', customer: 'CUS' }

export const ACCENT = '#ff6b1a'      // safety orange: alerts, the selection, the number that matters
export const MOON = '#ece9e1'
export const INK = MOON, INK2 = '#a9b0bf', INK3 = '#7d869a'
export const GRID = 'rgba(236,233,225,0.07)', AXIS = 'rgba(236,233,225,0.18)'
export const NEUTRAL = '#4a5a78'     // bars and lines that are context, not the point

// Status palette: reserved, always shown with an icon and a label.
export const STATUS = {
  ok: { color: '#0aac23', icon: '●', label: 'OK' },
  watch: { color: '#fbb315', icon: '▲', label: 'Watch' },
  critical: { color: '#dc3c3d', icon: '■', label: 'Critical' },
} as const

// Disrupted carries the accent; the other two are context, told apart by dash as well as colour.
export const SCENARIO_STYLE: Record<Scenario, { color: string; dash?: string; label: string }> = {
  normal: { color: '#a9b0bf', dash: '2 4', label: 'Normal' },
  disrupted: { color: ACCENT, label: 'Disrupted' },
  mitigated: { color: '#00a888', dash: '6 4', label: 'Mitigated (alternatives)' },
}

// Sequential ramp for magnitudes (dependency share, risk rank): navy -> moon white, one hue family.
const RAMP = ['#1a2742', '#2b3a56', '#42516c', '#5e6b84', '#818aa0', '#a9afbd', '#d8d6cf']
export const RAMP_CSS = `linear-gradient(90deg,${RAMP[0]},${RAMP[3]},${RAMP[6]})`
export const ramp = (t: number) => RAMP[Math.max(0, Math.min(RAMP.length - 1, Math.floor(t * RAMP.length)))]
/** Text colour that reads on a ramp fill. */
export const onRamp = (fill?: string) => (fill && RAMP.indexOf(fill) >= 4 ? '#0a1222' : MOON)

export const TOOLTIP = {
  contentStyle: { fontSize: 12, background: '#16233b', border: '1px solid rgba(236,233,225,0.12)', borderRadius: 8, color: MOON },
  labelStyle: { color: INK2 },
  itemStyle: { color: MOON },
  cursor: { fill: 'rgba(236,233,225,0.04)' },
}
export const TICK = { fontSize: 11, fill: INK3 }

export const fmt = (v: number | null | undefined, digits = 0) =>
  v === null || v === undefined || Number.isNaN(v) ? '—' : v.toLocaleString(undefined, { maximumFractionDigits: digits, minimumFractionDigits: digits })
export const pct = (v: number | null | undefined, digits = 0) => (v === null || v === undefined ? '—' : `${(v * 100).toFixed(digits)}%`)
