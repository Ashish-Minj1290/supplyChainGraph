import { useCallback, useEffect, useState } from 'react'

export interface AsyncState<T> {
  data: T | null
  error: Error | null
  loading: boolean
  reload: () => void
}

/** Run `fn` whenever `deps` change; ignore responses that arrive after a newer request started.
 *  Loading is derived (the last answer belongs to an older request), so no state is set inside the effect.
 *  While a new request runs, the previous data stays on screen. */
export function useApi<T>(fn: (() => Promise<T>) | null, deps: unknown[]): AsyncState<T> {
  const [tick, setTick] = useState(0)
  const reload = useCallback(() => setTick((t) => t + 1), [])
  const key = JSON.stringify([...deps, tick])
  const [res, setRes] = useState<{ key: string | null; data: T | null; error: Error | null }>({ key: null, data: null, error: null })

  useEffect(() => {
    if (!fn) return
    let live = true
    fn().then(
      (data) => live && setRes({ key, data, error: null }),
      (error: Error) => live && setRes({ key, data: null, error }),
    )
    return () => {
      live = false
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [key, fn === null])

  if (!fn) return { data: null, error: null, loading: false, reload }
  const done = res.key === key
  return { data: res.data, error: done ? res.error : null, loading: !done, reload }
}
