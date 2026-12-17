import { useEffect, useLayoutEffect, useRef, useState } from 'react'
import { TOUR } from './tourSteps'

type Rect = { top: number; left: number; width: number; height: number }
const PAD = 6, CARD_W = 340

export function Tour({ index, onIndex, onClose }: { index: number; onIndex: (i: number) => void; onClose: () => void }) {
  const step = TOUR[index]
  const [rect, setRect] = useState<Rect | null>(null)
  const [missing, setMissing] = useState(false)
  const card = useRef<HTMLDivElement>(null)
  const [cardH, setCardH] = useState(180)

  // Find the target once its panel has loaded, scroll it into view, then keep tracking it while data loads.
  useEffect(() => {
    let found = false
    const t0 = Date.now()
    const id = setInterval(() => {
      const el = document.querySelector<HTMLElement>(`[data-tour="${step.target}"]`)
      if (!el) {
        if (Date.now() - t0 > 4000) setMissing(true)
        return
      }
      if (!found) {
        found = true
        setMissing(false)
        el.scrollIntoView({ block: 'center', behavior: matchMedia('(prefers-reduced-motion: reduce)').matches ? 'auto' : 'smooth' })
      }
      const r = el.getBoundingClientRect()
      setRect((p) => (p && p.top === r.top && p.left === r.left && p.width === r.width && p.height === r.height ? p
        : { top: r.top, left: r.left, width: r.width, height: r.height }))
    }, 120)
    return () => { clearInterval(id); setRect(null); setMissing(false) }
  }, [step.target, index])

  useLayoutEffect(() => { if (card.current) setCardH(card.current.offsetHeight) }, [index, rect])

  useEffect(() => {
    const key = (e: KeyboardEvent) => {
      if (e.key === 'Escape') onClose()
      else if (e.key === 'ArrowRight' && index < TOUR.length - 1) onIndex(index + 1)
      else if (e.key === 'ArrowLeft' && index > 0) onIndex(index - 1)
    }
    addEventListener('keydown', key)
    return () => removeEventListener('keydown', key)
  }, [index, onIndex, onClose])

  const vw = innerWidth, vh = innerHeight
  const w = Math.min(CARD_W, vw - 24)
  let pos: { top: number; left: number }
  if (!rect) pos = { top: vh / 2 - cardH / 2, left: vw / 2 - w / 2 }
  else {
    const below = rect.top + rect.height + PAD + 12
    const top = below + cardH < vh - 12 ? below : Math.max(12, rect.top - PAD - 12 - cardH)
    pos = { top: Math.min(top, vh - cardH - 12), left: Math.min(Math.max(12, rect.left), vw - w - 12) }
  }

  return (
    <>
      {rect ? (
        <div key={index} aria-hidden className="tour-spot pointer-events-none fixed z-40 rounded-xl border-2 border-accent transition-[top,left,width,height] duration-200"
          style={{ top: rect.top - PAD, left: rect.left - PAD, width: rect.width + 2 * PAD, height: rect.height + 2 * PAD,
                   boxShadow: '0 0 0 9999px rgb(7 13 26 / 0.72)' }} />
      ) : <div aria-hidden className="pointer-events-none fixed inset-0 z-40 bg-[rgb(7_13_26/0.72)]" />}
      <div ref={card} role="dialog" aria-modal="false" aria-labelledby="tour-title" key={`c${index}`}
        className="rise fixed z-50 rounded-xl border border-line bg-raised p-5 text-sm shadow-[0_8px_24px_rgb(0_0_0/0.4)]"
        style={{ top: pos.top, left: pos.left, width: w }}>
        <div className="flex items-baseline justify-between gap-3">
          <h2 id="tour-title" className="lcd text-[15px] text-ink">{step.title}</h2>
          <span className="num shrink-0 text-xs text-ink-3">{index + 1} / {TOUR.length}</span>
        </div>
        <p className="mt-2 text-xs leading-5 text-ink-2">{step.body}</p>
        {missing && <p className="mt-2 text-xs text-ink-3">This panel has not loaded yet; the API may still be working</p>}
        <div className="mt-4 flex items-center gap-2">
          <button onClick={onClose} className="text-xs text-ink-3 transition-colors duration-150 hover:text-ink">Skip tour</button>
          <div className="ml-auto flex gap-2">
            {index > 0 && (
              <button onClick={() => onIndex(index - 1)}
                className="rounded-lg border border-line px-3 py-1.5 text-xs text-ink transition-colors duration-150 hover:bg-[#1f2e4a]">Back</button>
            )}
            <button autoFocus onClick={() => (index < TOUR.length - 1 ? onIndex(index + 1) : onClose())}
              className="rounded-lg bg-ink px-3 py-1.5 text-xs font-medium text-page transition-colors duration-150 hover:bg-white">
              {index < TOUR.length - 1 ? 'Next' : 'Done'}
            </button>
          </div>
        </div>
        <div className="mt-4 flex gap-1" aria-hidden>
          {TOUR.map((_, i) => <span key={i} className={`h-0.5 flex-1 rounded-full transition-colors duration-200 ${i <= index ? 'bg-accent' : 'bg-line'}`} />)}
        </div>
      </div>
    </>
  )
}
