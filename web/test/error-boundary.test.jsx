/* The page crash that blanked the whole app, pinned.
 *
 * Opponent.jsx read `stats.table_sizes.length` against a server that predated
 * the field. React unmounted the tree and the result was a black screen with
 * no message, no nav and no way to tell a crash from a hang; finding the
 * cause took a whole session. Server and bundle drift apart whenever one is
 * restarted or rebuilt without the other, so this is a recurring shape.
 *
 * WHAT THIS DOES NOT COVER, so nobody reads more into a pass than is there:
 * React only invokes error boundaries when rendering on the CLIENT. The
 * server renderer lets the error propagate instead, so renderToString cannot
 * exercise this, and a real end-to-end test needs a DOM -- jsdom or a
 * browser -- which this package does not carry and which is not worth a
 * dependency for one component.
 *
 * So this tests the contract React keys on: a class exposing
 * getDerivedStateFromError IS an error boundary, and what it renders once it
 * holds an error is the part that was written here. The wiring between those
 * two is React's, not ours.
 *
 * Run with `npm test`. No framework: esbuild already ships with vite.
 */
import { ErrorBoundary } from '../src/components.jsx'

let failed = 0
const check = (name, cond, detail) => {
  if (cond) return console.log('  ok   ' + name)
  console.error('  FAIL ' + name + (detail ? '\n       ' + detail : ''))
  failed++
}

const text = (node) => {
  if (node == null || node === false) return ''
  if (typeof node === 'string' || typeof node === 'number') return String(node)
  if (Array.isArray(node)) return node.map(text).join(' ')
  return text(node.props?.children)
}

check('it is an error boundary at all',
      typeof ErrorBoundary.getDerivedStateFromError === 'function')

const boom = new TypeError("Cannot read properties of undefined (reading 'length')")
check('an error is moved into state, which is what remounts the fallback',
      ErrorBoundary.getDerivedStateFromError(boom).error === boom)

const crashed = new ErrorBoundary({ children: 'the page' })
crashed.state = ErrorBoundary.getDerivedStateFromError(boom)
const shown = text(crashed.render())
check('the page is replaced, not left blank', shown.length > 0)
check('the real error text is shown, not a generic apology',
      shown.includes("reading 'length'"), shown)
check('the likely cause is named', /out of step/.test(shown), shown)
check('it says the data is fine, since that was the first fear',
      /not the parse/.test(shown), shown)

const healthy = new ErrorBoundary({ children: 'the page' })
healthy.state = { error: null }
check('a healthy page is passed through untouched',
      healthy.render() === 'the page')

console.log(failed ? `\n${failed} failed` : '\nerror boundary ok')
process.exit(failed ? 1 : 0)
