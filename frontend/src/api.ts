// Typed client for the SupplyGraph FastAPI backend (Phase 7). Every number on the dashboard comes from here.
export const NODE_TYPES = ['supplier', 'factory', 'warehouse', 'distributor', 'customer'] as const
export type NodeType = (typeof NODE_TYPES)[number]

export class ApiError extends Error {
  status: number
  constructor(status: number, message: string) {
    super(message)
    this.status = status
  }
}

// VITE_API_URL points a deployed build at the hosted backend (e.g. Render); locally /api is proxied by Vite.
const API_URL: string | undefined = import.meta.env?.VITE_API_URL
const BASE = API_URL ? API_URL.replace(/\/+$/, '') : '/api'
const UNREACHABLE = API_URL
  ? 'Cannot reach the backend. On the free hosting plan it sleeps when idle and takes about a minute to wake up: wait, then reload.'
  : 'Cannot reach the API. Is the FastAPI server running on port 8000?'

// Static demo build (VITE_DEMO=1, e.g. on Vercel): no Python server, so read the real API responses that
// scripts/export_demo.py saved to public/demo/. Same rule as key() there.
const DEMO = import.meta.env?.VITE_DEMO === '1'
export const demoKey = (path: string) => path.replace(/^\/+/, '').replace(/[^A-Za-z0-9_.-]/g, '_') + '.json'
const NOT_IN_DEMO = 'Not included in the online demo. Run the project locally for live inference on any input.'

async function demoRequest<T>(path: string, init?: RequestInit): Promise<T> {
  if (init?.method === 'POST' && path === '/simulations') {
    const b = JSON.parse(String(init.body))  // precomputed runs, saved under their inputs (config defaults 28/56)
    path = `/sim/${b.supplier_id}/${b.week}/${b.severity}/${b.duration_days ?? 28}/${b.horizon_days ?? 56}`
  }
  const res = await fetch(`/demo/${demoKey(path)}`).catch(() => null)
  const body = res?.ok ? await res.json().catch(() => null) : null  // a missing file may come back as HTML
  if (body === null) throw new ApiError(404, NOT_IN_DEMO)
  return body as T
}

/** Retry `fn` while the backend is unreachable (status 0/502/503/504), for up to `waitMs`. */
export async function retryWhileWaking<T>(fn: () => Promise<T>, waitMs: number, stepMs = 5000): Promise<T> {
  const until = Date.now() + waitMs
  for (;;) {
    try {
      return await fn()
    } catch (e) {
      const waking = e instanceof ApiError && [0, 502, 503, 504].includes(e.status)
      if (!waking || Date.now() + stepMs > until) throw e
      await new Promise((r) => setTimeout(r, stepMs))
    }
  }
}

// A free Render instance sleeps when idle and needs ~50 s to wake: keep GETs waiting instead of failing.
const WAKE_MS = API_URL ? 90_000 : 0

async function request<T>(path: string, init?: RequestInit): Promise<T> {
  if (DEMO) return demoRequest<T>(path, init)
  return init?.method ? requestOnce<T>(path, init) : retryWhileWaking(() => requestOnce<T>(path), WAKE_MS)
}

async function requestOnce<T>(path: string, init?: RequestInit): Promise<T> {
  let res: Response
  try {
    res = await fetch(`${BASE}${path}`, { headers: { 'Content-Type': 'application/json' }, ...init })
  } catch {
    throw new ApiError(0, UNREACHABLE)
  }
  const body = await res.json().catch(() => null)
  // the dev/preview proxy answers 502/504 without a JSON body when FastAPI is down
  if ((res.status === 502 || res.status === 504) && !body) throw new ApiError(res.status, UNREACHABLE)
  if (!res.ok) {
    const d = body?.detail
    const msg = Array.isArray(d)
      ? d.map((e: { loc?: string[]; msg: string }) => `${e.loc?.slice(1).join('.')}: ${e.msg}`).join('; ')
      : d
    throw new ApiError(res.status, msg ?? `${res.status} ${res.statusText}`)
  }
  return body as T
}

const qs = (p: Record<string, string | number | boolean | undefined | null>) => {
  const s = new URLSearchParams()
  Object.entries(p).forEach(([k, v]) => v !== undefined && v !== null && v !== '' && s.set(k, String(v)))
  const out = s.toString()
  return out ? `?${out}` : ''
}

// ---- types (mirror src/supplygraph/api) ---------------------------------------------------------------
export interface Health {
  status: string; weeks: number; suppliers: number; data_sha256: string
  model_loaded: boolean; model: string | null; model_error: string | null; database: string
}
export interface Week { week: number; snapshot_date: string; split: string; scoreable_by_model: boolean }
export interface GraphSummary {
  node_counts: Record<NodeType, number>; edge_counts: Record<string, number>; weeks: number; first_date: string; last_date: string
}
export interface NetNode { id: string; type: NodeType; tier: number; region: string; downstream_customers: number; demand_exposure_units: number }
export interface NetEdge { edge_id?: string; source: string; target: string; relation: string; share: number | null; base_lead_time_days?: number | null }
export interface Network { nodes: NetNode[]; edges: NetEdge[] }
export interface AnalyticsRow {
  node_id: string; node_type: NodeType; in_degree: number; out_degree: number; betweenness: number
  downstream_customers: number; demand_exposure_units: number; customers_cut_if_removed: number; n_alternatives: number | null
}
export interface NodeDetail {
  node_id: string; node_type: NodeType; attributes: Record<string, string | number>
  analytics: AnalyticsRow
  upstream: { src_id: string; relation: string; share: number | null }[]
  downstream: { dst_id: string; relation: string; share: number | null }[]
}
export interface RiskRow { supplier_id: string; rank: number; risk: Record<string, number>; flag: Record<string, number>; calibrated: Record<string, number> | null }
export interface RiskTable {
  kind: 'gnn_prediction'; week: number; snapshot_date: string; model: string; horizons: number[]
  thresholds: Record<string, number>; meaning: string; rows: RiskRow[]
}
export interface GnnBlock {
  available: boolean; reason?: string; model?: string; week?: number; risk?: Record<string, number>
  flag?: Record<string, number>; rank_among_suppliers?: number; n_suppliers?: number; meaning?: string
}
/** One real forward pass of the trained model for one supplier (GET /gnn/trace). */
export interface GnnTrace {
  kind: 'gnn_prediction'; supplier_id: string; week: number; model: string; input_features: string[]
  architecture: {
    hidden: number; heads: number; hgt_layers: number; window: number; uses_graph: boolean; uses_raw_features: boolean
    uses_gru: boolean; input_dims: Record<NodeType, number>; horizons: number[]; edge_types: [string, string, string][]
  }
  steps: { week: number; snapshot_date: string; input: number[]; encoded?: number[]; message_passed?: number[]; memory?: number[] }[]
  logits: number[]; probability: Record<string, number>; threshold: Record<string, number>
  neighbours: { node_id: string; type: NodeType; relation: string; probability_without: number; influence: number }[]
  influence_meaning: string; meaning: string
}
export interface SupplierRisk { supplier_id: string; week: number; observed_history: Record<string, number | string>[]; gnn_prediction: GnnBlock }
export interface Trend {
  supplier_id: string; meaning: string
  points: { week: number; snapshot_date: string; risk: Record<string, number>; rank_among_suppliers: number }[]
}
export interface AnalyticsSummary {
  single_points_of_failure: number; suppliers_without_alternative: number
  top_single_points_of_failure: { node_id: string; node_type: NodeType; customers_cut_if_removed: number }[]
  top_supplier_exposure: { node_id: string; demand_exposure_units: number; downstream_customers: number }[]
}
export interface InventoryRow {
  entity_id: string; entity_type: 'factory' | 'warehouse' | 'distributor'; on_hand_end_units: number
  avg_daily_demand_units: number; days_of_cover: number; fill_rate: number; status: 'critical' | 'watch' | 'ok'
  upstream_gnn_risk: number | null
  upstream_risk_percentile: number | null
}
export interface Inventory { week: number; snapshot_date: string; status_rule: string; note: string; counts: Record<string, number>; rows: InventoryRow[] }
export interface InventoryHistory { entity_id: string; rows: (InventoryRow & { week: number; snapshot_date: string })[] }

export interface SimulationRequest { supplier_id: string; week?: number; severity: number; duration_days?: number; horizon_days?: number }
export interface ScenarioSummary {
  customer_unmet_units: number; customer_unmet_units_reachable: number; facility_unserved_units_reachable: number
  customers_with_unmet_demand_reachable: number; stocked_nodes_stocking_out_reachable: number
  first_stockout_day_reachable: number | null; customer_service_level: number
}
export const SCENARIOS = ['normal', 'disrupted', 'mitigated'] as const
export type Scenario = (typeof SCENARIOS)[number]
export interface SimNode {
  node_id: string; node_type: NodeType; dependency_share: number; exposure_units_per_week: number
  on_hand_units: number; daily_consumption_units: number; static_days_of_cover: number | null
  analytic_days_to_stockout: number | null
  [k: string]: string | number | null
}
export interface Alternative {
  factory_id: string; lost_units_per_week: number; candidate_id: string; compatibility: string
  already_supplies_factory: boolean; disrupted_at_week: boolean; spare_capacity_units_per_week: number
  lead_time_days: number; cost_index: number; cost_vs_primary: number; score: number; allocated_units_per_week: number
}
export interface Simulation {
  id: number; created_at: string
  inputs: { supplier_id: string; week: number; severity: number; duration_days: number; horizon_days: number; kind: string }
  deterministic_simulation: {
    kind: string
    supplier: {
      demand_units_per_week: number; capacity_units_per_week: number; capacity_during_disruption_units_per_week: number
      supply_lost_share: number; utilisation_normal: number
    }
    reachable_downstream: Record<string, string[]>
    summary: Record<Scenario, ScenarioSummary>
    nodes: SimNode[]; alternatives: Alternative[]
    inventory_trajectories: Record<Scenario, Record<string, number[]>>
    assumptions: string[]
  }
  gnn_prediction: GnnBlock
}
export interface SimulationListItem {
  id: number; created_at: string; supplier_id: string; week: number; severity: number; duration_days: number
  horizon_days: number; impact_facility_unserved_units: number; impact_customer_unmet_units: number
}
type MS = [number, number]
export interface ModelRun {
  run: string; model: string
  test: { pr_auc: number; roc_auc: number; precision: number; recall: number; f1: number; prevalence: number; n: number; positives: number; ci95?: { pr_auc: MS; roc_auc: MS } }
  val: { pr_auc: number }
}
export interface ModelMetrics { data: string; runs: ModelRun[]; hgt_mean_std: { test: Record<string, MS> } | null }
export interface TemporalMetrics {
  data: string; horizons: number[]; prevalence: Record<string, number>
  test_mean_std: Record<string, Record<string, Record<string, MS>>>
  paired_hgt_gru_vs_hgt_only: Record<string, { diff: number[]; mean: number; std: number; gru_better: number; seeds: number[] }>
}

// ---- endpoints ----------------------------------------------------------------------------------------
export const api = {
  health: () => request<Health>('/health'),
  weeks: () => request<Week[]>('/weeks'),
  graphSummary: () => request<GraphSummary>('/graph/summary'),
  network: (includeAlternatives: boolean) => request<Network>(`/graph/network${qs({ include_alternatives: includeAlternatives })}`),
  node: (id: string) => request<NodeDetail>(`/graph/nodes/${id}`),
  downstream: (id: string) => request<{ root: string; nodes: { id: string; type: NodeType }[]; edges: NetEdge[] }>(`/graph/downstream/${id}`),
  risk: (week: number, horizon?: number, top = 200) => request<RiskTable>(`/risk${qs({ week, horizon, top })}`),
  supplierRisk: (id: string, week: number) => request<SupplierRisk>(`/risk/${id}${qs({ week, history_weeks: 8 })}`),
  trend: (id: string, toWeek: number) => request<Trend>(`/risk/${id}/trend${qs({ to_week: toWeek })}`),
  analyticsNodes: (node_type?: NodeType, sort_by = 'demand_exposure_units', limit = 50) =>
    request<AnalyticsRow[]>(`/analytics/nodes${qs({ node_type, sort_by, limit })}`),
  analyticsSummary: () => request<AnalyticsSummary>('/analytics/summary'),
  inventory: (week: number, entity_type?: string, limit = 200) => request<Inventory>(`/inventory${qs({ week, entity_type, limit })}`),
  inventoryHistory: (id: string, toWeek: number) => request<InventoryHistory>(`/inventory/${id}${qs({ to_week: toWeek })}`),
  simulate: (body: SimulationRequest) => request<Simulation>('/simulations', { method: 'POST', body: JSON.stringify(body) }),
  simulations: (limit = 20) => request<SimulationListItem[]>(`/simulations${qs({ limit })}`),
  simulation: (id: number) => request<Simulation>(`/simulations/${id}`),
  modelMetrics: () => request<ModelMetrics>('/metrics/models'),
  temporalMetrics: () => request<TemporalMetrics>('/metrics/temporal'),
  gnnTrace: (id: string, week: number) => request<GnnTrace>(`/gnn/trace/${id}${qs({ week })}`),
}
