// Frontend unit tests with Node's built-in runner (no extra dependency): `npm test`.
// Covers the API client's error mapping, the number formatters and the guided-tour wiring.
import assert from 'node:assert/strict'
import { readdirSync, readFileSync } from 'node:fs'
import { join } from 'node:path'
import { afterEach, test } from 'node:test'
import { api, ApiError, demoKey, retryWhileWaking } from '../src/api.ts'
import { TOUR } from '../src/components/tourSteps.ts'
import { fmt, onRamp, pct, ramp } from '../src/theme.ts'

const realFetch = globalThis.fetch
afterEach(() => { globalThis.fetch = realFetch })
const respond = (status: number, body: unknown, statusText = '') => {
  globalThis.fetch = async () => new Response(body === null ? 'not json' : JSON.stringify(body), { status, statusText })
}

test('a network failure becomes a clear "cannot reach the API" error', async () => {
  globalThis.fetch = async () => { throw new TypeError('fetch failed') }
  await assert.rejects(api.health(), (e: ApiError) => e instanceof ApiError && e.status === 0 && /Cannot reach the API/.test(e.message))
})

test('a proxy 502/504 without a JSON body is reported as the API being down', async () => {
  respond(502, null)
  await assert.rejects(api.weeks(), (e: ApiError) => e.status === 502 && /Cannot reach the API/.test(e.message))
})

test('FastAPI validation errors are turned into readable field messages', async () => {
  respond(422, { detail: [{ loc: ['query', 'week'], msg: 'Input should be greater than or equal to 0' }] })
  await assert.rejects(api.risk(-1), (e: ApiError) => e.status === 422 && e.message === 'week: Input should be greater than or equal to 0')
})

test('a plain detail string is passed through, and success returns the body', async () => {
  respond(404, { detail: "unknown node 'SUP_9999'" })
  await assert.rejects(api.node('SUP_9999'), (e: ApiError) => e.status === 404 && e.message === "unknown node 'SUP_9999'")
  respond(200, { status: 'ok' })
  assert.deepEqual(await api.health(), { status: 'ok' })
})

test('query strings skip empty values', async () => {
  let url = ''
  globalThis.fetch = async (input) => { url = String(input); return new Response('{}', { status: 200 }) }
  await api.risk(48)
  assert.equal(url, '/api/risk?week=48&top=200')
})

test('formatters show a dash for missing values and clamp the colour ramp', () => {
  assert.equal(fmt(null), '—')
  assert.equal(fmt(undefined), '—')
  assert.equal(fmt(Number.NaN), '—')
  assert.equal(pct(0.125, 1), '12.5%')
  assert.equal(pct(null), '—')
  assert.equal(ramp(-1), ramp(0))
  assert.equal(ramp(2), ramp(1))
  assert.notEqual(onRamp(ramp(0)), onRamp(ramp(1)))   // light text on dark fills, dark text on light fills
})

test('every guided-tour step points at an element that exists in the source', () => {
  const src = (dir: string): string[] => readdirSync(dir, { withFileTypes: true })
    .flatMap((d) => (d.isDirectory() ? src(join(dir, d.name)) : d.name.endsWith('.tsx') ? [readFileSync(join(dir, d.name), 'utf8')] : []))
  const code = src(join(import.meta.dirname, '..', 'src')).join('\n')
  for (const step of TOUR) {
    const anchor = new RegExp(`(data-tour|tour)=\\{?[^>\\n]*['"]${step.target}['"]`)
    assert.match(code, anchor, `tour step "${step.title}" targets data-tour="${step.target}", which no component sets`)
  }
})

test('demo file names match scripts/export_demo.py key()', () => {
  assert.equal(demoKey('/risk?week=51&horizon=2&top=200'), 'risk_week_51_horizon_2_top_200.json')
  assert.equal(demoKey('/sim/SUP_0028/51/1/56/84'), 'sim_SUP_0028_51_1_56_84.json')
  for (const f of ['risk_week_51_horizon_2_top_200.json', 'sim_SUP_0028_51_1_56_84.json', 'graph_nodes_SUP_0000.json'])
    assert.ok(readdirSync(join(import.meta.dirname, '..', 'public', 'demo')).includes(f), f)
})

test('a sleeping backend is retried until it answers; real errors are not retried', async () => {
  let calls = 0
  const wakes = () => (++calls < 3 ? Promise.reject(new ApiError(0, 'down')) : Promise.resolve('ok'))
  assert.equal(await retryWhileWaking(wakes, 1000, 1), 'ok')
  assert.equal(calls, 3)
  calls = 0
  const bad = () => { calls++; return Promise.reject(new ApiError(422, 'bad week')) }
  await assert.rejects(retryWhileWaking(bad, 1000, 1), (e: ApiError) => e.status === 422)
  assert.equal(calls, 1)
})
