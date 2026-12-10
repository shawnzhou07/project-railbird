import { NavLink, Outlet, useLocation } from 'react-router-dom'
import { ErrorBoundary } from './components.jsx'

export default function App() {
  // Keyed on the path so navigating away clears a crash: an error boundary
  // holds its error until it is remounted, and without this a single bad
  // page would look like every page being broken.
  const { pathname } = useLocation()
  return (
    <>
      <header>
        <NavLink className="brand" to="/">railbird</NavLink>
        <span className="sub">poker hands from screen recordings</span>
        <nav className="top">
          <NavLink to="/" end>sessions</NavLink>
          <NavLink to="/me">my stats</NavLink>
          <NavLink to="/opponents">opponents</NavLink>
          <NavLink to="/shape">pot shape</NavLink>
          <NavLink to="/ingest">ingest</NavLink>
          <NavLink to="/settings" title="settings" aria-label="settings">⚙</NavLink>
        </nav>
      </header>
      <main>
        <ErrorBoundary key={pathname}><Outlet /></ErrorBoundary>
      </main>
    </>
  )
}
