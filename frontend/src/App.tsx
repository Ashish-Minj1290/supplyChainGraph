import { lazy, Suspense, useState } from 'react'
import { api } from './api'
import { Tour } from './components/Tour'
import { TOUR } from './components/tourSteps'
import { ErrorState, Loading } from './components/ui'
import { useApi } from './hooks'
// one chunk per tab (charts and the graph library load only when their tab opens)
const GnnLivePage = lazy(() => import('./pages/GnnLive'))
const InventoryPage = lazy(() => import('./pages/Inventory'))
const MetricsPage = lazy(() => import('./pages/Metrics'))
const NetworkPage = lazy(() => import('./pages/Network'))
const OverviewPage = lazy(() => import('./pages/Overview'))
const RiskPage = lazy(() => import('./pages/Risk'))
const SimulationPage = lazy(() => import('./pages/Simulation'))

const TABS = [
  ['overview', 'Overview'], ['network', 'Network'], ['risk', 'Supplier risk'], ['gnn', 'GNN live'],
  ['inventory', 'Inventory'], ['simulation', 'Simulation'], ['metrics', 'Model evaluation'],
] as const
export type Tab = (typeof TABS)[number][0]

export default function App() {
  const [tab, setTab] = useState<Tab>('overview')
  const [chosenWeek, setWeek] = useState<number | null>(null)
  const [simSupplier, setSimSupplier] = useState<string | null>(null)
  const [tour, setTour] = useState<number | null>(null)
  const goStep = (i: number) => { setTab(TOUR[i].tab); setTour(i) }
  const health = useApi(api.health, [])
  const weeks = useApi(api.weeks, [])

  // default: latest week the model can score
  const week = chosenWeek ?? (weeks.data?.length
    ? weeks.data.filter((w) => w.scoreable_by_model).at(-1)?.week ?? weeks.data[weeks.data.length - 1].week : null)

  const simulate = (supplier: string) => {
    setSimSupplier(supplier)
    setTab('simulation')
  }
  const w = weeks.data?.find((x) => x.week === week)
  const loadError = health.error ?? weeks.error

  return (
    <div className="min-h-screen">
      <header className="sticky top-0 z-20 border-b border-line bg-deep">
        <div className="mx-auto flex max-w-[1600px] flex-wrap items-center gap-x-6 gap-y-2 px-4 pt-3 sm:px-6">
          <div className="flex items-baseline gap-3">
            <span className="lcd text-lg leading-none text-ink">SupplyGraph</span>
            <span className="hidden text-xs text-ink-3 md:inline">Supplier disruption risk and what-if simulation</span>
          </div>
          <div className="ml-auto flex flex-wrap items-center gap-3 text-xs">
            {weeks.data && week !== null && (
              <label data-tour="week" className="flex items-center gap-2 text-ink-2">
                Snapshot week
                <select
                  value={week}
                  onChange={(e) => setWeek(Number(e.target.value))}
                  className="num rounded-lg border border-line bg-raised px-2 py-1 text-ink focus:outline-none"
                >
                  {weeks.data.map((x) => (
                    <option key={x.week} value={x.week} disabled={!x.scoreable_by_model}>
                      W{x.week} · {x.snapshot_date}{x.split !== 'none' ? ` · ${x.split}` : ''}
                    </option>
                  ))}
                </select>
              </label>
            )}
            {health.data && (
              <span className="flex items-center gap-1.5 text-ink-2" title={health.data.model_error ?? health.data.model ?? ''}>
                <span aria-hidden className="h-1.5 w-1.5 rounded-full" style={{ background: health.data.model_loaded ? '#0aac23' : '#dc3c3d' }} />
                {health.data.model_loaded ? `Model ${health.data.model}` : 'Model unavailable'} · DB {health.data.database}
              </span>
            )}
            <span className="rounded-md border border-accent/50 px-2 py-0.5 text-accent">Synthetic data</span>
            {import.meta.env.VITE_DEMO === '1' && (
              <span className="rounded-md border border-ink/20 px-2 py-0.5 text-ink-2" title="Real model outputs, precomputed for the latest week">Static demo</span>
            )}
            <button data-tour="tour-button" onClick={() => goStep(0)} disabled={week === null}
              className="rounded-lg border border-line bg-raised px-2.5 py-1 text-ink transition-colors duration-150 hover:bg-[#1f2e4a] disabled:opacity-40">
              Guided tour
            </button>
          </div>
        </div>
        <nav className="mx-auto mt-2 flex max-w-[1600px] gap-1 overflow-x-auto px-2 sm:px-4" aria-label="Sections">
          {TABS.map(([id, label]) => (
            <button
              key={id}
              onClick={() => setTab(id)}
              aria-current={tab === id ? 'page' : undefined}
              className={`whitespace-nowrap border-b-2 px-3 py-2.5 text-sm transition-colors duration-150 ${tab === id ? 'border-accent text-ink' : 'border-transparent text-ink-3 hover:text-ink'}`}
            >
              {label}
            </button>
          ))}
        </nav>
      </header>

      <main className="mx-auto max-w-[1600px] px-4 py-6 sm:px-6">
        {loadError ? (
          <ErrorState error={loadError} onRetry={() => { health.reload(); weeks.reload() }} />
        ) : week === null || !w ? (
          <Loading label="Connecting to the API" />
        ) : (
          <Suspense fallback={<Loading />}>
            {tab === 'overview' && <OverviewPage week={week} go={setTab} onSimulate={simulate} />}
            {tab === 'network' && <NetworkPage week={week} onSimulate={simulate} />}
            {tab === 'risk' && <RiskPage week={week} onSimulate={simulate} />}
            {tab === 'gnn' && <GnnLivePage key={week} week={week} />}
            {tab === 'inventory' && <InventoryPage week={week} />}
            {tab === 'simulation' && <SimulationPage week={week} preset={simSupplier} />}
            {tab === 'metrics' && <MetricsPage />}
          </Suspense>
        )}
      </main>
      <footer className="mx-auto max-w-[1600px] border-t border-line px-4 py-6 text-xs leading-5 text-ink-3 sm:px-6">
        Data: synthetic network (configs/default.toml), not a real supply chain. GNN probabilities are uncalibrated, so compare ranks.
        Simulation results are deterministic flow arithmetic under stated assumptions.
      </footer>
      {tour !== null && <Tour index={tour} onIndex={goStep} onClose={() => setTour(null)} />}
    </div>
  )
}
