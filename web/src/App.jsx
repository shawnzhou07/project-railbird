import { NavLink, Outlet } from 'react-router-dom'

export default function App() {
  return (
    <>
      <header>
        <NavLink className="brand" to="/">railbird</NavLink>
        <span className="sub">poker hands from screen recordings</span>
        <nav className="top">
          <NavLink to="/" end>sessions</NavLink>
          <NavLink to="/opponents">opponents</NavLink>
          <NavLink to="/ingest">ingest</NavLink>
          <NavLink to="/settings" title="settings" aria-label="settings">⚙</NavLink>
        </nav>
      </header>
      <main><Outlet /></main>
    </>
  )
}
