/* The format every number on the opponent page is rendered in.
 *
 * `24 (26/123)` -- the rate with no percent sign, then the counts it came
 * from. It is PT4's own shape and it is the whole contract between the
 * battery and the page, so it is pinned here rather than left to whoever
 * next edits the JSX.
 *
 * The counts are not decoration and must not become optional. docs/stats.md 6
 * forbids a bare percentage outright: VPIP needs ~800 opportunities to be
 * worth +/-3 points and this corpus holds hundreds of hands, so a value with
 * no sample beside it is precision the data does not have.
 *
 * Rendered with renderToString, which is enough here: StatCell is pure and
 * has no effects, no refs and no event handlers. Run with `npm test`.
 */
import { renderToString } from 'react-dom/server'

import { StatCell } from '../src/components.jsx'

let failed = 0
const check = (name, cond, detail) => {
  if (cond) return console.log('  ok   ' + name)
  console.error('  FAIL ' + name + (detail ? '\n       ' + detail : ''))
  failed++
}

const plain = (s) => renderToString(s).replace(/<[^>]+>/g, '').replace(/\s+/g, ' ').trim()

const rate = (over) => ({
  kind: 'rate', key: 'vpip', label: 'VPIP', note: '',
  k: 26, n: 123, value: 21.1, min_n: 73, readable: true, unobserved: 0,
  ...over,
})

check('the rate, then the counts behind it, and no percent sign',
      plain(<StatCell stat={rate({ value: 24.4 })} />) === '24 (26/123)',
      plain(<StatCell stat={rate({ value: 24.4 })} />))

check('rounds to a whole number -- a tenth of a point is noise at this n',
      plain(<StatCell stat={rate({ value: 21.14 })} />) === '21 (26/123)',
      plain(<StatCell stat={rate({ value: 21.14 })} />))

const thin = plain(<StatCell stat={rate({ n: 12, k: 3, value: 25, readable: false })} />)
check('a value below its minimum sample says so instead of standing alone',
      thin.includes('25 (3/12)') && /too few/.test(thin), thin)
check('and the minimum is named, so the reader knows what would fix it',
      thin.includes('73'), thin)

const none = plain(<StatCell stat={rate({ n: 0, k: 0, value: null })} />)
check('no opportunities is a dash and a reason, never a zero',
      none.includes('—') && /no opportunities/.test(none), none)
check('an empty denominator never renders as 0',
      !/\b0\b/.test(none), none)

const dropped = plain(<StatCell stat={rate({ unobserved: 9 })} />)
check('rows dropped as unobserved are reported, not silently shed',
      /9 dropped as unobserved/.test(dropped), dropped)

const count = plain(<StatCell stat={{ kind: 'count', k: 36, n: null, value: null }} />)
check('a count is just the count -- no denominator, so no rate', count === '36', count)

console.log(failed ? `\n${failed} failed` : '\nstat cell ok')
process.exit(failed ? 1 : 0)
