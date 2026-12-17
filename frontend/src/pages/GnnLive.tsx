import { useEffect, useRef, useState } from 'react'
import type { ReactNode } from 'react'
import { CartesianGrid, Line, LineChart, ReferenceDot, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import type { GnnTrace } from '../api'
import { Async, Card, Empty, ErrorState, Loading, TypeBadge } from '../components/ui'
import { useApi } from '../hooks'
import { ACCENT, AXIS, GRID, MOON, TICK, TOOLTIP, TYPE_COLOR } from '../theme'

// Diverging scale for tensor values: cool blue below 0, warm amber above, the card surface at 0.
const NEG = '51,140,237', POS = '210,142,5'
const cell = (v: number, max: number) => `rgba(${v < 0 ? NEG : POS},${Math.min(1, Math.abs(v) / (max || 1)).toFixed(3)})`
const absMax = (rows: (number[] | undefined)[]) => Math.max(1e-9, ...rows.flatMap((r) => (r ?? []).map(Math.abs)))
const STAGES = ['Input features', 'Type encoder', 'HGT message passing', 'GRU memory', 'Risk head'] as const

/** Animate a number towards its new value (ease-out), so changes are visible rather than swapped. */
function useTween(v: number, ms = 600) {
  const [x, setX] = useState(v)
  const from = useRef(v)
  useEffect(() => {
    const a = from.current, t0 = performance.now()
    let raf = 0
    const step = (t: number) => {
      const k = Math.min(1, (t - t0) / ms), y = a + (v - a) * (1 - (1 - k) ** 3)
      from.current = y
      setX(y)
      if (k < 1) raf = requestAnimationFrame(step)
    }
    raf = requestAnimationFrame(step)
    return () => cancelAnimationFrame(raf)
  }, [v, ms])
  return x
}

function Strip({ values, max, names, label }: { values?: number[]; max: number; names?: string[]; label?: ReactNode }) {
  if (!values) return null
  return (
    <div className="flex items-center gap-2">
      {label && <span className="num w-9 shrink-0 text-[11px] text-ink-3">{label}</span>}
      <div className="flex min-w-0 flex-1 gap-px" role="img" aria-label={`${values.length} values`}>
        {values.map((v, i) => (
          <span key={i} title={`${names?.[i] ?? `dim ${i}`}: ${v.toFixed(3)}`}
            className="h-3 min-w-0 flex-1 rounded-[2px] transition-colors duration-300" style={{ background: cell(v, max) }} />
        ))}
      </div>
    </div>
  )
}

function Stage({ n, phase, title, shape, children }: { n: number; phase: number; title: string; shape: string; children: ReactNode }) {
  const lit = phase >= n, now = phase === n
  return (
    <div className={`rounded-xl border bg-surface p-4 transition-[opacity,border-color] duration-300 ${lit ? 'opacity-100' : 'opacity-30'} ${now ? 'border-accent/70' : 'border-line'}`}>
      <div className="flex items-baseline justify-between gap-2">
        <h3 className="lcd text-[13px] text-ink">{n + 1}. {title}</h3>
        <span className="num text-[11px] text-ink-3">{shape}</span>
      </div>
      <div className="mt-3 space-y-1.5">{children}</div>
    </div>
  )
}

/** Connector between stages; a dot travels along it while data moves to the next stage. */
function Flow({ active }: { active: boolean }) {
  return (
    <div className="relative hidden h-px self-center bg-axis xl:block" aria-hidden>
      {active && <span className="flow-dot absolute -top-[3px] left-0 h-[7px] w-[7px] rounded-full bg-accent" style={{ ['--flow' as string]: '12px' }} />}
    </div>
  )
}

/** Ego network: neighbours send messages into the supplier; edge width = size of their measured influence. */
function Ego({ t, active }: { t: GnnTrace; active: boolean }) {
  const ns = t.neighbours.slice(0, 8)
  const maxInf = Math.max(1e-9, ...ns.map((n) => Math.abs(n.influence)))
  const W = 260, H = 150, cx = 200, cy = H / 2
  const pos = ns.map((_, i) => ({ x: 70, y: ns.length === 1 ? cy : 16 + (i * (H - 32)) / (ns.length - 1) }))
  return (
    <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img" aria-label={`${ns.length} neighbours sending messages to ${t.supplier_id}`}>
      {ns.map((n, i) => {
        const d = `M${pos[i].x + 8},${pos[i].y} C${(pos[i].x + cx) / 2},${pos[i].y} ${(pos[i].x + cx) / 2},${cy} ${cx - 12},${cy}`
        return (
          <g key={n.node_id}>
            <path id={`m${i}`} d={d} fill="none" stroke={MOON} strokeOpacity={0.35} strokeWidth={0.75 + (3 * Math.abs(n.influence)) / maxInf}
              strokeDasharray={n.relation === 'alternative_supplier_for' ? '3 3' : undefined} />
            {active && (
              <circle r={2.5} fill={ACCENT} opacity={0}>
                <animateMotion dur="1.1s" begin={`${i * 0.12}s`} repeatCount="3"><mpath href={`#m${i}`} /></animateMotion>
                <animate attributeName="opacity" values="0;1;1;0" dur="1.1s" begin={`${i * 0.12}s`} repeatCount="3" />
              </circle>
            )}
            <circle cx={pos[i].x} cy={pos[i].y} r={6} fill={TYPE_COLOR[n.type]} />
            <text x={pos[i].x - 10} y={pos[i].y + 3.5} textAnchor="end" fontSize={9} fill="#a9b0bf">{n.node_id}</text>
          </g>
        )
      })}
      <circle cx={cx} cy={cy} r={11} fill={TYPE_COLOR.supplier} stroke={ACCENT} strokeWidth={2} />
      <text x={cx} y={cy + 25} textAnchor="middle" fontSize={10} fill={MOON}>{t.supplier_id}</text>
    </svg>
  )
}

function Prob({ label, p, thr }: { label: string; p: number; thr: number }) {
  const x = useTween(p)
  const flag = p >= thr
  return (
    <div>
      <div className="flex items-baseline justify-between">
        <span className="text-[11px] text-ink-3">P(start {label})</span>
        <span className={`lcd text-xl ${flag ? 'text-accent' : 'text-ink'}`}>{x.toFixed(3)}</span>
      </div>
      <div className="relative mt-1 h-1 rounded-full bg-raised">
        <div className="h-1 rounded-full bg-ink-2" style={{ width: `${x * 100}%` }} />
        <span className="absolute -top-1 h-3 w-px bg-accent" style={{ left: `${thr * 100}%` }} title={`alert threshold ${thr}`} />
      </div>
      <div className="mt-1 text-[11px] text-ink-3">{flag ? '▲ above' : 'below'} alert threshold {thr.toFixed(3)}</div>
    </div>
  )
}

export default function GnnLivePage({ week }: { week: number }) {
  const risk = useApi(() => api.risk(week), [week])
  const [chosen, setChosen] = useState<string | null>(null)
  const supplier = chosen ?? risk.data?.rows[0]?.supplier_id ?? null
  const [viewWeek, setViewWeek] = useState(week)
  const [playing, setPlaying] = useState(false)
  const trace = useApi(supplier ? () => api.gnnTrace(supplier, viewWeek) : null, [supplier, viewWeek])
  const trend = useApi(supplier ? () => api.trend(supplier, week) : null, [supplier, week])
  const t = trace.data
  const minWeek = (t?.architecture.window ?? 4) - 1
  const from = Math.max(minWeek, week - 11)

  // Forward-pass animation: stages light up in order whenever a supplier is (re)traced
  const [phase, setPhase] = useState(-1)
  const [run, setRun] = useState(0)
  const ready = t !== null
  useEffect(() => {
    if (!ready) return
    const ids = [0, 1, 2, 3, 4, 5].map((p) => setTimeout(() => setPhase(p), 120 + p * 750))
    return () => ids.forEach(clearTimeout)
  }, [run, ready, supplier])

  // Week playback: re-run the real model one week at a time and let the numbers move
  useEffect(() => {
    if (!playing || trace.loading) return
    const id = setTimeout(() => (viewWeek >= week ? setPlaying(false) : setViewWeek(viewWeek + 1)), 1100)
    return () => clearTimeout(id)
  }, [playing, viewWeek, week, trace.loading])

  const pick = (s: string) => { setChosen(s); setPlaying(false); setViewWeek(week) }
  const h = t ? `h${Math.max(...t.architecture.horizons)}` : 'h3'
  const maxInf = t ? Math.max(0, ...t.neighbours.map((n) => Math.abs(n.influence))) : 0
  const share = (v: number) => (maxInf ? (Math.abs(v) / maxInf) * 50 : 0)

  return (
    <div className="space-y-4">
      <Card tour="gnn-controls" title="GNN live: one prediction, layer by layer" kind="prediction"
        subtitle="Every number below is read from a real forward pass of the trained model"
        actions={
          <>
            <label className="flex items-center gap-2 text-xs text-ink-2">
              Supplier
              <select value={supplier ?? ''} onChange={(e) => pick(e.target.value)} disabled={!risk.data}
                className="num rounded-lg border border-line bg-raised px-2 py-1 text-xs text-ink focus:outline-none">
                {risk.data?.rows.map((r) => <option key={r.supplier_id} value={r.supplier_id}>{r.supplier_id} · rank {r.rank}</option>)}
              </select>
            </label>
            <button onClick={() => { setPlaying(false); setViewWeek(week); setRun((r) => r + 1) }} disabled={!t}
              className="rounded-lg border border-line bg-raised px-3 py-1.5 text-xs text-ink transition-colors duration-150 hover:bg-[#1f2e4a] disabled:opacity-40">
              Replay forward pass
            </button>
            <button onClick={() => { if (playing) setPlaying(false); else { setViewWeek(from); setPhase(5); setPlaying(true) } }} disabled={!t}
              className="rounded-lg bg-ink px-3 py-1.5 text-xs font-medium text-page transition-colors duration-150 hover:bg-white disabled:opacity-40">
              {playing ? 'Pause' : `Play weeks ${from}–${week}`}
            </button>
          </>
        }>
        {risk.error ? <ErrorState error={risk.error} onRetry={risk.reload} /> : !supplier ? <Loading /> : trace.error ? (
          <ErrorState error={trace.error} onRetry={trace.reload} />
        ) : !t ? <Loading label="Running the model" /> : (
          <>
            <div className="mb-4 flex flex-wrap items-center gap-x-6 gap-y-2 text-xs text-ink-2">
              <span>Target week <span className="lcd text-sm text-ink">W{t.week}</span>{trace.loading && ' · updating'}</span>
              <span>Window {t.steps.map((s) => `W${s.week}`).join(' → ')}</span>
              <span>{t.model} · hidden {t.architecture.hidden} · {t.architecture.heads} heads · {t.architecture.hgt_layers} HGT layer</span>
              <span className="flex items-center gap-2">
                <span className="h-2.5 w-6 rounded-sm" style={{ background: `linear-gradient(90deg,rgba(${NEG},1),rgba(${NEG},0))` }} />below 0
                <span className="h-2.5 w-6 rounded-sm" style={{ background: `linear-gradient(90deg,rgba(${POS},0),rgba(${POS},1))` }} />above 0
              </span>
            </div>
            <div data-tour="gnn-pipeline" className="grid gap-3 xl:grid-cols-[1.25fr_16px_1fr_16px_1.15fr_16px_1fr_16px_0.9fr]">
              <Stage n={0} phase={phase} title={STAGES[0]} shape={`${t.input_features.length} per week`}>
                {t.steps.map((s) => <Strip key={s.week} label={`W${s.week}`} values={s.input} max={absMax(t.steps.map((x) => x.input))} names={t.input_features} />)}
                <p className="pt-1 text-[11px] leading-4 text-ink-3">Scaled supplier signals: health, load, lead time, fill rate, disruption history, region</p>
              </Stage>
              <Flow active={phase === 1} />
              <Stage n={1} phase={phase} title={STAGES[1]} shape={`→ ${t.architecture.hidden}`}>
                {t.steps.map((s) => <Strip key={s.week} label={`W${s.week}`} values={s.encoded} max={absMax(t.steps.map((x) => x.encoded))} />)}
                <p className="pt-1 text-[11px] leading-4 text-ink-3">Each node type has its own encoder, so all five tiers share one {t.architecture.hidden}-d space</p>
              </Stage>
              <Flow active={phase === 2} />
              <Stage n={2} phase={phase} title={STAGES[2]} shape={`${t.architecture.heads} heads`}>
                <Ego t={t} active={phase === 2} />
                <Strip label={`W${t.week}`} values={t.steps.at(-1)?.message_passed} max={absMax(t.steps.map((x) => x.message_passed))} />
              </Stage>
              <Flow active={phase === 3} />
              <Stage n={3} phase={phase} title={STAGES[3]} shape={`${t.architecture.window} steps`}>
                {t.steps.map((s, k) => (
                  <div key={s.week} className="transition-opacity duration-300"
                    style={{ opacity: phase === 3 ? 1 : phase < 3 ? 0.25 : 1, transitionDelay: phase === 3 ? `${k * 160}ms` : '0ms' }}>
                    <Strip label={`W${s.week}`} values={s.memory} max={absMax(t.steps.map((x) => x.memory))} />
                  </div>
                ))}
                <p className="pt-1 text-[11px] leading-4 text-ink-3">Reads the weeks oldest first; the last row is the summary the head sees</p>
              </Stage>
              <Flow active={phase === 4} />
              <Stage n={4} phase={phase} title={STAGES[4]} shape="MLP → sigmoid">
                <div className="space-y-3">
                  {t.architecture.horizons.map((hz) => <Prob key={hz} label={`≤ ${hz} wk`} p={t.probability[`h${hz}`]} thr={t.threshold[`h${hz}`]} />)}
                </div>
              </Stage>
            </div>
          </>
        )}
      </Card>

      <div className="grid gap-4 lg:grid-cols-[minmax(0,1.2fr)_minmax(0,1fr)]">
        <Card tour="gnn-playback" title="How the prediction moves week to week" kind="prediction"
          subtitle={`P(start ≤ ${h.slice(1)} wk) for ${supplier ?? '—'}; each point uses only snapshots up to that week`}>
          <Async state={trend} isEmpty={(d) => d.points.length === 0} empty="No forecast weeks">
            {(d) => (
              <div className="h-56">
                <ResponsiveContainer>
                  <LineChart data={d.points.map((p) => ({ week: p.week, risk: p.risk[h] }))} margin={{ top: 8, right: 12, bottom: 0, left: -12 }}>
                    <CartesianGrid stroke={GRID} vertical={false} />
                    <XAxis dataKey="week" tick={TICK} stroke={AXIS} tickFormatter={(w) => `W${w}`} />
                    <YAxis tick={TICK} stroke={AXIS} domain={['auto', 'auto']} tickFormatter={(v) => v.toFixed(2)} />
                    {t && <ReferenceLine y={t.threshold[h]} stroke={ACCENT} strokeDasharray="4 3" strokeOpacity={0.6} />}
                    <Tooltip {...TOOLTIP} labelFormatter={(w) => `Week ${w}`} formatter={(v) => [Number(v).toFixed(4), 'probability']} />
                    <Line dataKey="risk" stroke={MOON} strokeWidth={1.5} dot={false} isAnimationActive={false} />
                    {t && <ReferenceDot x={t.week} y={t.probability[h]} r={5} fill={ACCENT} stroke="#0f1a2e" strokeWidth={2} />}
                  </LineChart>
                </ResponsiveContainer>
              </div>
            )}
          </Async>
          <p className="mt-2 text-xs text-ink-3">The orange dot is the week shown in the pipeline. Press Play weeks to watch it move; dashed line = alert threshold</p>
        </Card>

        <Card tour="gnn-neighbours" title="What the neighbours contribute" kind="prediction" subtitle="Remove one neighbour's messages, re-run the model, compare">
          {!t ? <Loading /> : t.neighbours.length === 0 ? <Empty>No incoming edges for this supplier</Empty> : (
            <>
              <ul className="space-y-2 text-xs">
                {t.neighbours.map((n) => (
                  <li key={n.node_id} className="grid grid-cols-[72px_96px_minmax(0,1fr)_64px] items-center gap-3">
                    <span className="num text-ink">{n.node_id}</span>
                    <TypeBadge type={n.type} />
                    <div className="relative h-1.5 rounded-full bg-raised" aria-hidden>
                      <span className="absolute inset-y-0 left-1/2 w-px bg-axis" />
                      <span className="absolute inset-y-0 rounded-full transition-[width,left] duration-300"
                        style={{ background: `rgb(${n.influence < 0 ? NEG : POS})`, width: `${share(n.influence)}%`, left: n.influence < 0 ? `${50 - share(n.influence)}%` : '50%' }} />
                    </div>
                    <span className="num text-right text-ink-2">{n.influence >= 0 ? '+' : ''}{n.influence.toFixed(4)}</span>
                  </li>
                ))}
              </ul>
              <p className="mt-4 text-xs leading-5 text-ink-2">
                Largest effect <span className="lcd text-ink">{maxInf.toFixed(4)}</span> on a probability of {t.probability[h].toFixed(4)}.
                {maxInf < 0.005 && ' For this supplier the trained model barely uses its neighbours; its own signals drive the prediction. This matches the evaluation, where the graph models did not clearly beat the tabular baselines.'}
              </p>
              <p className="mt-2 text-[11px] leading-4 text-ink-3">Bars are scaled to the largest effect in this list. {t.influence_meaning}</p>
            </>
          )}
        </Card>
      </div>
    </div>
  )
}
