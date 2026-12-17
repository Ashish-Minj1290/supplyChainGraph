import { useState } from 'react'
import { Bar, BarChart, CartesianGrid, ReferenceLine, ResponsiveContainer, Tooltip, XAxis, YAxis } from 'recharts'
import { api } from '../api'
import { Async, Card, Select, Table } from '../components/ui'
import { useApi } from '../hooks'
import { AXIS, GRID, INK3, NEUTRAL, TICK, TOOLTIP } from '../theme'

const VARIANT_LABEL: Record<string, string> = {
  hgt_only: 'HGT only (1 week)', hgt_gru: 'HGT + GRU (4 weeks) — main', hgt_raw_w1: 'HGT + raw, no history',
  gru_no_graph: 'GRU, no graph', hgt_gru_no_raw: 'HGT + GRU, no raw features', hgt_gru_w8: 'HGT + GRU (8 weeks)',
}
const ms = (x?: [number, number]) => (x ? `${x[0].toFixed(3)} ± ${x[1].toFixed(3)}` : '—')

export default function MetricsPage() {
  const models = useApi(api.modelMetrics, [])
  const temporal = useApi(api.temporalMetrics, [])
  const [horizon, setHorizon] = useState('3')

  return (
    <div className="space-y-4">
      <p data-tour="metrics-banner" className="rounded-lg border border-accent/40 px-4 py-3 text-xs leading-5 text-ink-2">
        All results come from offline evaluation on <strong className="font-medium text-ink">synthetic</strong> data (test weeks 43–48, scored once). They show how the methods behave on the
        simulator, not real-world performance. PR-AUC of random ranking equals the positive rate.
      </p>
      <div className="grid gap-4 xl:grid-cols-2">
        <Card title="Phases 3–4: baselines vs HGT (3-week horizon)" subtitle="Same 1,200 test rows for every model" kind="evaluation">
          <Async state={models} isEmpty={(m) => m.runs.length === 0}>
            {(m) => {
              const prev = m.runs[0].test.prevalence
              return (
                <>
                  <div className="h-60">
                    <ResponsiveContainer>
                      <BarChart data={m.runs.map((r) => ({ run: r.run.replace('__', ' · ').replace('tabular+graph', 'tab+graph'), pr_auc: r.test.pr_auc }))}
                        margin={{ top: 8, right: 8, bottom: 40, left: -12 }}>
                        <CartesianGrid stroke={GRID} vertical={false} />
                        <XAxis dataKey="run" tick={{ ...TICK, fontSize: 10 }} stroke={AXIS} angle={-25} textAnchor="end" interval={0} />
                        <YAxis tick={TICK} stroke={AXIS} domain={[0, 'auto']} />
                        <ReferenceLine y={prev} stroke={INK3} strokeDasharray="4 3" label={{ value: `random ${prev.toFixed(3)}`, fontSize: 10, fill: INK3, position: 'insideTopLeft' }} />
                        <Tooltip {...TOOLTIP} formatter={(v) => [Number(v).toFixed(3), 'test PR-AUC']} />
                        <Bar dataKey="pr_auc" fill={NEUTRAL} radius={[4, 4, 0, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <Table>
                    <thead><tr><th>Run</th><th>Test PR-AUC [95% CI]</th><th>ROC-AUC</th><th>Precision</th><th>Recall</th><th>F1</th><th>Val PR-AUC</th></tr></thead>
                    <tbody>
                      {m.runs.map((r) => (
                        <tr key={r.run}>
                          <td className="font-medium">{r.run}</td>
                          <td>{r.test.pr_auc.toFixed(3)}{r.test.ci95 && <span className="text-ink-2"> [{r.test.ci95.pr_auc[0].toFixed(3)}, {r.test.ci95.pr_auc[1].toFixed(3)}]</span>}</td>
                          <td>{r.test.roc_auc.toFixed(3)}</td><td>{r.test.precision.toFixed(3)}</td><td>{r.test.recall.toFixed(3)}</td>
                          <td>{r.test.f1.toFixed(3)}</td><td className="text-ink-2">{r.val.pr_auc.toFixed(3)}</td>
                        </tr>
                      ))}
                      {m.hgt_mean_std && <tr><td className="font-medium">HGT mean ± std (seeds)</td><td>{ms(m.hgt_mean_std.test.pr_auc)}</td><td>{ms(m.hgt_mean_std.test.roc_auc)}</td><td /><td /><td>{ms(m.hgt_mean_std.test.f1)}</td><td /></tr>}
                    </tbody>
                  </Table>
                  <p className="mt-2 text-xs text-ink-2">Test positives: {m.runs[0].test.positives} of {m.runs[0].test.n}. Differences inside the intervals are not meaningful.</p>
                </>
              )
            }}
          </Async>
        </Card>

        <Card title="Phase 5: temporal model by horizon and ablations" subtitle="Test PR-AUC, mean ± std over seeds" kind="evaluation"
          actions={<Select label="Chart horizon" value={horizon} onChange={setHorizon} options={['1', '2', '3'].map((x) => ({ value: x, label: `${x} wk` }))} />}>
          <Async state={temporal} isEmpty={(t) => Object.keys(t.test_mean_std).length === 0}>
            {(t) => {
              const variants = Object.keys(t.test_mean_std)
              const prev = t.prevalence[horizon]
              return (
                <>
                  <div className="h-60">
                    <ResponsiveContainer>
                      <BarChart data={variants.map((v) => ({ v: VARIANT_LABEL[v] ?? v, pr: t.test_mean_std[v][horizon].pr_auc[0], sd: t.test_mean_std[v][horizon].pr_auc[1] }))}
                        layout="vertical" margin={{ top: 4, right: 24, bottom: 4, left: 8 }}>
                        <CartesianGrid stroke={GRID} horizontal={false} />
                        <XAxis type="number" tick={TICK} stroke={AXIS} domain={[0, 'auto']} />
                        <YAxis type="category" dataKey="v" width={170} tick={TICK} stroke={AXIS} />
                        <ReferenceLine x={prev} stroke={INK3} strokeDasharray="4 3" label={{ value: 'random', fontSize: 10, fill: INK3, position: 'top' }} />
                        <Tooltip {...TOOLTIP} formatter={(v, _n, item) => [`${Number(v).toFixed(3)} ± ${item.payload.sd.toFixed(3)}`, `test PR-AUC, ≤ ${horizon} wk`]} />
                        <Bar dataKey="pr" fill={NEUTRAL} radius={[0, 4, 4, 0]} isAnimationActive={false} />
                      </BarChart>
                    </ResponsiveContainer>
                  </div>
                  <Table>
                    <thead><tr><th>Variant</th>{t.horizons.map((h) => <th key={h}>≤ {h} wk (random {t.prevalence[h].toFixed(3)})</th>)}</tr></thead>
                    <tbody>
                      {variants.map((v) => (
                        <tr key={v}><td className="font-medium">{VARIANT_LABEL[v] ?? v}</td>
                          {t.horizons.map((h) => <td key={h}>{ms(t.test_mean_std[v][h].pr_auc)}</td>)}</tr>
                      ))}
                    </tbody>
                  </Table>
                  <div className="mt-3 text-xs font-medium">HGT + GRU minus HGT only (paired by seed)</div>
                  <Table>
                    <tbody>
                      {Object.entries(t.paired_hgt_gru_vs_hgt_only).map(([h, d]) => (
                        <tr key={h}><td>≤ {h} wk</td><td>{d.mean >= 0 ? '+' : ''}{d.mean.toFixed(3)} ± {d.std.toFixed(3)}</td>
                          <td className="text-ink-2">GRU better in {d.gru_better} of {d.seeds.length} seeds</td></tr>
                      ))}
                    </tbody>
                  </Table>
                  <p className="mt-2 text-xs text-ink-2">{(() => {
                    const p = Object.values(t.paired_hgt_gru_vs_hgt_only)
                    if (!p.length) return 'Paired comparison not available.'
                    const better = p.filter((d) => d.mean > 0).length
                    return better === 0 ? 'Adding history (GRU) did not improve mean test PR-AUC over the single-week HGT at any horizon.'
                      : better === p.length ? 'Adding history (GRU) improved mean test PR-AUC at every horizon; check the seed spread before concluding.'
                      : `Adding history (GRU) improved mean test PR-AUC at ${better} of ${p.length} horizons.`
                  })()}</p>
                </>
              )
            }}
          </Async>
        </Card>
      </div>
    </div>
  )
}
