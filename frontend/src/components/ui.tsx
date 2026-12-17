import type { ReactNode } from 'react'
import type { NodeType } from '../api'
import type { AsyncState } from '../hooks'
import { STATUS, TYPE_COLOR, TYPE_LABEL } from '../theme'

// Where a number comes from. Quiet text; the GNN tag alone carries the accent mark, since it is the
// only output that is a learned guess rather than a measurement or arithmetic.
const KIND = {
  prediction: { text: 'GNN prediction', mark: 'bg-accent' },
  simulation: { text: 'Deterministic simulation', mark: 'bg-ink-2' },
  observed: { text: 'Observed data', mark: 'bg-ink-3' },
  structure: { text: 'Network analytics', mark: 'bg-ink-3' },
  evaluation: { text: 'Offline evaluation, synthetic data', mark: 'bg-ink-3' },
}
export type Kind = keyof typeof KIND

export function KindBadge({ kind }: { kind: Kind }) {
  return (
    <span className="inline-flex items-center gap-1.5 whitespace-nowrap text-[11px] text-ink-3">
      <span aria-hidden className={`h-1.5 w-1.5 rounded-full ${KIND[kind].mark}`} />
      {KIND[kind].text}
    </span>
  )
}

export function Card({ title, subtitle, actions, children, className = '', kind, tour }: {
  title?: ReactNode; subtitle?: ReactNode; actions?: ReactNode; children: ReactNode; className?: string; kind?: Kind; tour?: string
}) {
  return (
    <section data-tour={tour} className={`min-w-0 rounded-xl border border-line bg-surface ${className}`}>
      {(title || actions) && (
        <header className="flex flex-wrap items-start justify-between gap-3 px-5 pt-4">
          <div className="min-w-0">
            {title && <h2 className="lcd text-[15px] leading-5 text-ink">{title}</h2>}
            {(subtitle || kind) && (
              <p className="mt-1 flex flex-wrap items-center gap-x-3 gap-y-1 text-xs text-ink-2">
                {kind && <KindBadge kind={kind} />}
                {subtitle && <span>{subtitle}</span>}
              </p>
            )}
          </div>
          {actions && <div className="flex flex-wrap items-center gap-3">{actions}</div>}
        </header>
      )}
      <div className="p-5 pt-4">{children}</div>
    </section>
  )
}

export function Stat({ label, value, hint, accent }: { label: string; value: ReactNode; hint?: ReactNode; accent?: boolean }) {
  return (
    <div className="rounded-xl border border-line bg-surface px-5 py-4">
      <div className="text-xs text-ink-2">{label}</div>
      <div className={`lcd mt-3 text-[32px] leading-none ${accent ? 'text-accent' : 'text-ink'}`}>{value ?? '—'}</div>
      {hint && <div className="mt-2 text-xs text-ink-3">{hint}</div>}
    </div>
  )
}

const inputCls = 'rounded-lg border border-line bg-raised px-2.5 py-1.5 text-sm text-ink placeholder:text-ink-3 focus:border-ink-3 focus:outline-none'

export function Loading({ label = 'Loading' }: { label?: string }) {
  return (
    <div role="status" className="flex items-center justify-center gap-2 py-8 text-sm text-ink-2">
      <span className="h-3.5 w-3.5 animate-spin rounded-full border-2 border-line border-t-ink-2" />
      {label}
    </div>
  )
}

export function ErrorState({ error, onRetry, title = 'Could not load this panel' }: { error: Error; onRetry?: () => void; title?: string }) {
  return (
    <div role="alert" className="rounded-lg border border-[#dc3c3d]/40 bg-[#dc3c3d]/10 px-4 py-3 text-sm">
      <div className="font-medium text-ink">{title}</div>
      <div className="mt-1 break-words text-ink-2">{error.message}</div>
      {onRetry && <button onClick={onRetry} className="mt-3 rounded-lg border border-line bg-raised px-3 py-1.5 text-xs text-ink transition-colors duration-150 hover:bg-[#1f2e4a]">Retry</button>}
    </div>
  )
}

export function Empty({ children }: { children: ReactNode }) {
  return <div className="py-8 text-center text-sm text-ink-3">{children}</div>
}

/** Renders the loading / error / empty / data states of one request consistently. */
export function Async<T>({ state, children, isEmpty, empty = 'No data' }: {
  state: AsyncState<T>; children: (data: T) => ReactNode; isEmpty?: (d: T) => boolean; empty?: ReactNode
}) {
  if (state.error) return <ErrorState error={state.error} onRetry={state.reload} />
  if (state.loading) return <Loading />
  if (state.data === null || isEmpty?.(state.data)) return <Empty>{empty}</Empty>
  return <>{children(state.data)}</>
}

export function StatusBadge({ status }: { status: keyof typeof STATUS }) {
  const s = STATUS[status]
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-ink">
      <span aria-hidden className="text-[10px]" style={{ color: s.color }}>{s.icon}</span>
      {s.label}
    </span>
  )
}

export function TypeBadge({ type }: { type: NodeType }) {
  return (
    <span className="inline-flex items-center gap-1.5 text-xs text-ink-2">
      <span aria-hidden className="h-2 w-2 rounded-full" style={{ background: TYPE_COLOR[type] }} />
      {TYPE_LABEL[type]}
    </span>
  )
}

/** Thin magnitude bar for table cells. */
export function Bar({ value, max = 1, color = '#4a5a78' }: { value: number; max?: number; color?: string }) {
  return (
    <div className="h-1 w-full min-w-12 rounded-full bg-raised" aria-hidden>
      <div className="h-1 rounded-full" style={{ width: `${Math.max(0, Math.min(1, value / max)) * 100}%`, background: color }} />
    </div>
  )
}

export function Select<V extends string | number>({ label, value, onChange, options }: {
  label: string; value: V; onChange: (v: V) => void; options: { value: V; label: string }[]
}) {
  return (
    <label className="flex items-center gap-2 text-xs text-ink-2">
      {label}
      <select
        value={String(value)}
        onChange={(e) => onChange((typeof value === 'number' ? Number(e.target.value) : e.target.value) as V)}
        className={`${inputCls} py-1 text-xs`}
      >
        {options.map((o) => <option key={String(o.value)} value={String(o.value)}>{o.label}</option>)}
      </select>
    </label>
  )
}

export function Table({ children }: { children: ReactNode }) {
  return (
    <div className="-mx-5 overflow-x-auto">
      <table className="num w-full min-w-max border-collapse text-left text-xs [&_tbody_tr]:border-b [&_tbody_tr]:border-grid [&_tbody_tr:last-child]:border-0 [&_td]:h-8 [&_td]:px-5 [&_th]:h-8 [&_th]:px-5 [&_th]:font-normal [&_th]:text-ink-3 [&_thead_tr]:border-b [&_thead_tr]:border-line">
        {children}
      </table>
    </div>
  )
}
