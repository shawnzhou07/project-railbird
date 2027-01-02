import React from 'react'
import { createRoot } from 'react-dom/client'
import { BrowserRouter, Routes, Route } from 'react-router-dom'
import App from './App.jsx'
import Sessions from './pages/Sessions.jsx'
import Session from './pages/Session.jsx'
import Opponents from './pages/Opponents.jsx'
import Opponent from './pages/Opponent.jsx'
import Identity from './pages/Identity.jsx'
import Hand from './pages/Hand.jsx'
import Verify from './pages/Verify.jsx'
import Hero from './pages/Hero.jsx'
import Shape from './pages/Shape.jsx'
import Ingest from './pages/Ingest.jsx'
import Settings from './pages/Settings.jsx'
import './app.css'

createRoot(document.getElementById('root')).render(
  <React.StrictMode>
    <BrowserRouter>
      <Routes>
        <Route element={<App />}>
          <Route path="/" element={<Sessions />} />
          <Route path="/session/:id" element={<Session />} />
          <Route path="/me" element={<Hero />} />
          <Route path="/opponents" element={<Opponents />} />
          <Route path="/opponent/:id" element={<Opponent />} />
          <Route path="/identity" element={<Identity />} />
          <Route path="/hand/:id" element={<Hand />} />
          <Route path="/session/:id/verify" element={<Verify />} />
          <Route path="/shape" element={<Shape />} />
          <Route path="/ingest" element={<Ingest />} />
          <Route path="/settings" element={<Settings />} />
          <Route path="*" element={<p className="empty">No such page.</p>} />
        </Route>
      </Routes>
    </BrowserRouter>
  </React.StrictMode>,
)
