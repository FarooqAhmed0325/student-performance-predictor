// Real-browser test: builds the app, serves it, drives it with Chromium.
//
//   npm run e2e                                  # uses the built-in mock API
//   E2E_API_URL=http://localhost:8000 npm run e2e   # against the real backend
//                                                    (only the "ok-path" scenarios run)
//
// The bundle is built with esbuild in development mode on purpose: React then prints
// warnings (invalid props, key problems, ...) to the console, and this test fails on them.

import assert from 'node:assert/strict'
import fs from 'node:fs'
import http from 'node:http'
import path from 'node:path'
import { fileURLToPath } from 'node:url'
import { build } from 'esbuild'
import { chromium } from 'playwright'
import { startMockApi } from './mock-api.mjs'

const here = path.dirname(fileURLToPath(import.meta.url))
const root = path.resolve(here, '..')
const outDir = path.join(root, '.e2e-build')
const SHOTS = process.env.E2E_SCREENSHOT_DIR || path.join(outDir, 'screens')
const REAL_API = process.env.E2E_API_URL || null

// ------------------------------------------------------------------ static server
/** The exact headers production will send, read from vercel.json (so this test cannot drift). */
function productionHeaders(apiUrl) {
  const config = JSON.parse(fs.readFileSync(path.join(root, 'vercel.json'), 'utf8'))
  const headers = {}
  for (const rule of config.headers) {
    for (const { key, value } of rule.headers) {
      // Locally the mock API is plain http://127.0.0.1:PORT, which the production
      // `connect-src 'self' https:` would (correctly) refuse. Allow just that one origin.
      headers[key] = key === 'Content-Security-Policy'
        ? value.replace("connect-src 'self' https:", `connect-src 'self' https: ${apiUrl}`)
        : value
    }
  }
  return headers
}

function serveStatic(dir, port, extraHeaders = {}) {
  const types = { '.html': 'text/html', '.js': 'text/javascript', '.css': 'text/css' }
  const server = http.createServer((req, res) => {
    const file = path.join(dir, req.url === '/' ? 'index.html' : req.url.split('?')[0])
    if (!file.startsWith(dir) || !fs.existsSync(file) || fs.statSync(file).isDirectory()) {
      res.writeHead(404).end('not found')
      return
    }
    res.writeHead(200, { 'Content-Type': types[path.extname(file)] || 'application/octet-stream', ...extraHeaders })
    fs.createReadStream(file).pipe(res)
  })
  return new Promise((resolve) =>
    server.listen(port, '127.0.0.1', () => resolve({ server, port: server.address().port })),
  )
}

async function buildApp(apiUrl) {
  fs.rmSync(outDir, { recursive: true, force: true })
  await build({
    entryPoints: [path.join(root, 'src/main.jsx')],
    bundle: true,
    outdir: outDir,
    format: 'esm',
    jsx: 'automatic',
    loader: { '.js': 'jsx' },
    define: {
      'process.env.NODE_ENV': '"development"',
      'import.meta.env.VITE_API_URL': JSON.stringify(apiUrl),
    },
    logLevel: 'warning',
  })
  fs.writeFileSync(
    path.join(outDir, 'index.html'),
    `<!doctype html><html lang="en"><head><meta charset="UTF-8"/>
<meta name="viewport" content="width=device-width, initial-scale=1"/>
<title>Student Performance Predictor</title><link rel="stylesheet" href="/main.css"/></head>
<body><div id="root"></div><script type="module" src="/main.js"></script></body></html>`,
  )
}

// ------------------------------------------------------------------ tiny test runner
const results = []
async function scenario(name, fn, { mockOnly = false } = {}) {
  if (mockOnly && REAL_API) return
  try {
    await fn()
    results.push({ name, ok: true })
    console.log(`  ok   ${name}`)
  } catch (error) {
    results.push({ name, ok: false, error })
    console.log(`  FAIL ${name}\n       ${String(error.message).split('\n').join('\n       ')}`)
  }
}

// ------------------------------------------------------------------------- main
// 1. Pick the app's port first (the mock API must whitelist that origin for CORS),
// 2. start the mock API, 3. build the app against it, 4. serve it with production headers.
const portProbe = http.createServer()
await new Promise((resolve) => portProbe.listen(0, '127.0.0.1', resolve))
const appPort = portProbe.address().port
await new Promise((resolve) => portProbe.close(resolve))
const appOrigin = `http://127.0.0.1:${appPort}`
const mock = REAL_API ? null : await startMockApi({ allowedOrigin: appOrigin })
const apiUrl = REAL_API || mock.url
await buildApp(apiUrl)
const securityHeaders = productionHeaders(apiUrl)
const staticHolder = await serveStatic(outDir, appPort, securityHeaders)
fs.mkdirSync(SHOTS, { recursive: true })

const browser = await chromium.launch()
const consoleProblems = []

async function newPage(viewport = { width: 1100, height: 800 }) {
  const context = await browser.newContext({ viewport })
  const page = await context.newPage()
  page.on('pageerror', (error) => consoleProblems.push(`pageerror: ${error.message}`))
  page.on('console', (message) => {
    if (message.type() === 'error' || message.type() === 'warning') {
      consoleProblems.push(`console.${message.type()}: ${message.text()}`)
    }
  })
  await page.goto(appOrigin)
  await page.getByRole('heading', { name: 'Student Performance Predictor' }).waitFor()
  return page
}

const fill = async (page, hours, attendance, quiz) => {
  await page.getByLabel('Study hours per day').fill(String(hours))
  await page.getByLabel('Attendance').fill(String(attendance))
  await page.getByLabel('Quiz marks').fill(String(quiz))
}
const submit = (page) => page.getByRole('button', { name: /Predict performance|Predicting/ })
const isDisabled = (page) => submit(page).isDisabled()

console.log(`\nBrowser test against ${REAL_API ? 'REAL API ' + REAL_API : 'mock API'} (app at ${appOrigin})\n`)

await scenario('initial page: heading, three labelled inputs, enabled button, empty state', async () => {
  const page = await newPage()
  for (const label of ['Study hours per day', 'Attendance', 'Quiz marks']) {
    assert.equal(await page.getByLabel(label).isVisible(), true, label)
  }
  assert.equal(await isDisabled(page), false)
  assert.match(await page.locator('.empty-state').innerText(), /prediction will appear here/i)
  assert.equal(await page.locator('[role=alert]').count(), 0)
  await page.screenshot({ path: path.join(SHOTS, '01-initial.png'), fullPage: true })
  await page.context().close()
})

await scenario('submitting an empty form shows required errors, focuses the first, sends nothing', async () => {
  mock?.reset()
  const page = await newPage()
  await submit(page).click()
  const errors = await page.locator('.field-error').allInnerTexts()
  assert.equal(errors.length, 3)
  assert.ok(errors.every((text) => /required/.test(text)), errors.join('|'))
  assert.equal(await page.evaluate(() => document.activeElement.id), 'field-studyHours')
  assert.equal(await page.getByLabel('Study hours per day').getAttribute('aria-invalid'), 'true')
  if (mock) assert.equal(mock.postRequests().length, 0)
  await page.screenshot({ path: path.join(SHOTS, '02-empty-errors.png'), fullPage: true })
  await page.context().close()
}, { mockOnly: false })

await scenario('out-of-range and non-numeric input is rejected client-side, errors clear on edit', async () => {
  mock?.reset()
  const page = await newPage()
  await fill(page, 30, 150, 'abc')
  await submit(page).click()
  const text = (await page.locator('.field-error').allInnerTexts()).join(' | ')
  assert.match(text, /Study hours per day must be between 0 and 24/)
  assert.match(text, /Attendance must be between 0 and 100/)
  assert.match(text, /Quiz marks must be a number/)
  if (mock) assert.equal(mock.postRequests().length, 0)
  await page.getByLabel('Study hours per day').fill('5')
  assert.equal(await page.locator('#field-studyHours-error').count(), 0, 'error should clear when the user edits')
  await page.context().close()
})

await scenario('valid submit: button disabled + spinner while loading, then a colour-coded result', async () => {
  mock?.setMode('slow')
  const page = await newPage()
  await fill(page, 9, 98, 95)
  await submit(page).click()
  await page.getByRole('button', { name: 'Predicting…' }).waitFor()
  assert.equal(await isDisabled(page), true)
  assert.equal(await page.locator('.submit .spinner').count(), 1)
  await page.screenshot({ path: path.join(SHOTS, '03-loading.png'), fullPage: true })
  await page.locator('.result-card').waitFor()
  assert.equal(await isDisabled(page), false, 'button must be re-enabled after the response')
  assert.match(await page.locator('.result-label').innerText(), /Excellent/)
  assert.match(await page.locator('.result-card').getAttribute('class'), /tone-excellent/)
  assert.equal(await page.locator('.prob-row').count(), 3)
  await page.screenshot({ path: path.join(SHOTS, '04-result-excellent.png'), fullPage: true })
  if (mock) {
    assert.deepEqual(mock.postRequests().at(-1).body, { study_hours: 9, attendance: 98, quiz_marks: 95 })
  }
  await page.context().close()
})

await scenario('double-clicking submit sends exactly one request', async () => {
  mock?.reset()
  mock?.setMode('slow')
  const page = await newPage()
  await fill(page, 5, 80, 70)
  const button = submit(page)
  await button.dblclick()
  await page.locator('.result-card').waitFor()
  if (mock) assert.equal(mock.postRequests().length, 1)
  await page.context().close()
}, { mockOnly: true })

await scenario('a slow server shows the "still working" notice after 5 seconds, then the result', async () => {
  mock.reset()
  mock.setMode('slow')
  mock.state.delayMs = 6000
  const page = await newPage()
  await fill(page, 5, 80, 70)
  await submit(page).click()
  assert.equal(await page.locator('.slow-note').count(), 0, 'no notice right away')
  await page.locator('.slow-note').waitFor({ timeout: 7000 })
  assert.match(await page.locator('.slow-note').innerText(), /server may be waking up/)
  assert.equal(await isDisabled(page), true)
  await page.locator('.result-card').waitFor()
  assert.equal(await page.locator('.slow-note').count(), 0, 'notice disappears once the result arrives')
  mock.state.delayMs = 600
  await page.context().close()
}, { mockOnly: true })

await scenario('all-zero edge case is accepted and shown as At-Risk (red)', async () => {
  mock?.reset()
  const page = await newPage()
  await fill(page, 0, 0, 0)
  await submit(page).click()
  await page.locator('.result-card').waitFor()
  assert.match(await page.locator('.result-label').innerText(), /At-Risk/)
  assert.match(await page.locator('.result-card').getAttribute('class'), /tone-at-risk/)
  await page.screenshot({ path: path.join(SHOTS, '05-result-at-risk.png'), fullPage: true })
  await page.context().close()
})

await scenario('Enter key in a field submits the form; decimals work', async () => {
  mock?.reset()
  const page = await newPage()
  await fill(page, '4.5', '75.5', '60.25')
  await page.getByLabel('Quiz marks').press('Enter')
  await page.locator('.result-card').waitFor()
  if (mock) assert.deepEqual(mock.postRequests().at(-1).body, { study_hours: 4.5, attendance: 75.5, quiz_marks: 60.25 })
  await page.context().close()
})

await scenario('API down (connection dropped): "Service temporarily unavailable." and the form survives', async () => {
  mock.setMode('down')
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  const alert = page.getByRole('alert')
  await alert.waitFor()
  assert.match(await alert.innerText(), /Service temporarily unavailable\./)
  assert.equal(await isDisabled(page), false, 'user must be able to retry')
  assert.equal(await page.getByLabel('Attendance').inputValue(), '90', 'typed values must be kept')
  assert.equal(await page.locator('.result-card').count(), 0)
  await page.screenshot({ path: path.join(SHOTS, '06-service-unavailable.png'), fullPage: true })

  mock.setMode('ok') // the server comes back: retry works and the error disappears
  await submit(page).click()
  await page.locator('.result-card').waitFor()
  assert.equal(await page.locator('[role=alert]').count(), 0)
  await page.context().close()
}, { mockOnly: true })

await scenario('API unreachable (nothing listening): same safe message', async () => {
  const page = await newPage()
  await page.route('**/predict', (route) => route.abort('connectionrefused'))
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.getByRole('alert').waitFor()
  assert.match(await page.getByRole('alert').innerText(), /Service temporarily unavailable\./)
  await page.context().close()
})

await scenario('HTTP 503 shows "Service temporarily unavailable."; HTTP 500 shows a generic message', async () => {
  mock.setMode('http503')
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.getByRole('alert').waitFor()
  assert.match(await page.getByRole('alert').innerText(), /Service temporarily unavailable\./)

  mock.setMode('http500')
  await submit(page).click()
  await page.getByText('Something went wrong on our side').waitFor()
  assert.doesNotMatch(await page.getByRole('alert').innerText(), /Prediction failed|detail/)
  await page.context().close()
}, { mockOnly: true })

await scenario('non-JSON 200 response is handled without crashing', async () => {
  mock.setMode('badjson')
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.getByRole('alert').waitFor()
  assert.match(await page.getByRole('alert').innerText(), /unexpected response/i)
  await page.context().close()
}, { mockOnly: true })

await scenario('server-side 422 is mapped to the field, and clears once the user edits it', async () => {
  mock.setMode('force422')
  const page = await newPage()
  await fill(page, 6, 90, 80) // passes client validation; the server still says no
  await submit(page).click()
  await page.locator('#field-attendance-error').waitFor()
  assert.match(await page.locator('#field-attendance-error').innerText(), /less than or equal to 100/)
  assert.match(await page.getByRole('alert').innerText(), /correct the highlighted fields/i)
  assert.equal(await page.getByLabel('Attendance').getAttribute('aria-invalid'), 'true')
  await page.getByLabel('Attendance').fill('91')
  assert.equal(await page.locator('#field-attendance-error').count(), 0)
  await page.context().close()
}, { mockOnly: true })

await scenario('alert can be dismissed', async () => {
  mock.setMode('http503')
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.getByRole('alert').waitFor()
  await page.getByRole('button', { name: 'Dismiss error' }).click()
  assert.equal(await page.locator('[role=alert]').count(), 0)
  await page.context().close()
}, { mockOnly: true })

await scenario('HTTP 429 shows the rate-limit message (CORS lets the browser read it)', async () => {
  mock.setMode('http429')
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.getByRole('alert').waitFor()
  assert.match(await page.getByRole('alert').innerText(), /Too many requests/)
  assert.doesNotMatch(await page.getByRole('alert').innerText(), /Service temporarily unavailable/)
  assert.equal(await isDisabled(page), false)
  await page.context().close()
}, { mockOnly: true })

await scenario('production security headers are sent, the CSP is enforced, and the app still works under it', async () => {
  mock?.reset()
  // A separate context without the shared console tracking: this test provokes a CSP
  // violation on purpose, and records CSP messages itself.
  const context = await browser.newContext()
  const page = await context.newPage()
  const cspViolations = []
  page.on('console', (message) => {
    if (/Content Security Policy|Refused to/i.test(message.text())) cspViolations.push(message.text())
  })
  const response = await page.goto(appOrigin)
  const headers = response.headers()
  assert.match(headers['content-security-policy'], /default-src 'self'/)
  assert.match(headers['content-security-policy'], /frame-ancestors 'none'/)
  assert.equal(headers['x-content-type-options'], 'nosniff')
  assert.equal(headers['x-frame-options'], 'DENY')
  assert.ok(headers['referrer-policy'])

  // 1. The app itself is not broken by the policy (it rendered and works).
  await page.getByRole('heading', { name: 'Student Performance Predictor' }).waitFor()
  await fill(page, 9, 98, 95)
  await submit(page).click()
  await page.locator('.result-card').waitFor()
  assert.deepEqual(cspViolations, [], 'normal use must not trigger any CSP violation')

  // 2. The policy really blocks injected inline script (so it is not silently ignored).
  await page.evaluate(() => {
    const script = document.createElement('script')
    script.textContent = 'window.__injected = true'
    document.body.appendChild(script)
  })
  assert.equal(await page.evaluate(() => window.__injected), undefined, 'inline script must be blocked')
  assert.ok(cspViolations.length >= 1, 'the browser should have reported the blocked inline script')
  await context.close()
})

await scenario('CORS: the browser really sent a cross-origin preflight and the API allowed it', async () => {
  mock.reset()
  const page = await newPage()
  await fill(page, 6, 90, 80)
  await submit(page).click()
  await page.locator('.result-card').waitFor()
  assert.ok(mock.state.requests.some((r) => r.method === 'OPTIONS'), 'expected an OPTIONS preflight')
  await page.context().close()
}, { mockOnly: true })

await scenario('mobile (375px): no horizontal scrolling, inputs fully visible', async () => {
  mock?.reset()
  const page = await newPage({ width: 375, height: 700 })
  await fill(page, 9, 98, 95)
  await submit(page).click()
  await page.locator('.result-card').waitFor()
  const { scrollWidth, innerWidth } = await page.evaluate(() => ({
    scrollWidth: document.documentElement.scrollWidth,
    innerWidth: window.innerWidth,
  }))
  assert.ok(scrollWidth <= innerWidth, `page is ${scrollWidth}px wide in a ${innerWidth}px viewport`)
  await page.screenshot({ path: path.join(SHOTS, '07-mobile.png'), fullPage: true })
  await page.context().close()
})

await scenario('accessibility basics: single h1, labelled controls, focus ring, live region', async () => {
  const page = await newPage()
  assert.equal(await page.locator('h1').count(), 1)
  assert.equal(await page.locator('html').getAttribute('lang'), 'en')
  for (const input of await page.locator('input').all()) {
    assert.ok((await input.getAttribute('aria-describedby'))?.includes('hint'))
  }
  await page.getByLabel('Study hours per day').focus()
  const outline = await page.locator('.input-wrap').first().evaluate((el) => getComputedStyle(el).outlineStyle)
  assert.notEqual(outline, 'none', 'focused input needs a visible focus indicator')
  assert.equal(await page.locator('[aria-live=polite]').count() >= 1, true)
  await page.context().close()
})

await scenario('no console errors or React warnings during the whole run', async () => {
  assert.deepEqual(consoleProblems.filter((m) => !/Failed to load resource|net::ERR/.test(m)), [])
})

// ------------------------------------------------------------------------ report
await browser.close()
await new Promise((resolve) => staticHolder.server.close(resolve))
await mock?.close()

const failed = results.filter((r) => !r.ok)
console.log(`\n${results.length - failed.length}/${results.length} browser scenarios passed. Screenshots: ${SHOTS}`)
process.exit(failed.length ? 1 : 0)
