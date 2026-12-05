import { useCallback, useEffect, useState } from 'react'

// Every page does the same three things: load, show a spinner, show an error
// if it failed. This is that, once.
//
// `reload` is returned so a page that changes server state (ingest, reset) can
// refetch without a full navigation.
export function useAsync(fn, deps = []) {
  const [state, setState] = useState({ loading: true, data: null, error: null })
  const run = useCallback(() => {
    let live = true
    setState((s) => ({ ...s, loading: true, error: null }))
    fn().then(
      (data) => live && setState({ loading: false, data, error: null }),
      (error) => live && setState({ loading: false, data: null, error }),
    )
    return () => { live = false }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, deps)
  useEffect(run, [run])
  return { ...state, reload: run }
}
