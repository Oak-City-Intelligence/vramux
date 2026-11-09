// Load each saved graph into the editor and take its own Export (API).
//
// usage: node export.mjs <editor url> <in.json> <out.json>
//   in.json:  [{id, workflow}]
//   out.json: {id: {output} | {error}}, and out.json.log with the page's errors
//
// Needs the `playwright` package where node can resolve it (PLAYWRIGHT_DIR
// names the directory to resolve it from, e.g. a global node_modules).
import fs from 'node:fs'
import { createRequire } from 'node:module'

const require = createRequire(process.env.PLAYWRIGHT_DIR ? process.env.PLAYWRIGHT_DIR + '/' : import.meta.url)
const { chromium } = require('playwright')

const [url, inPath, outPath] = process.argv.slice(2)
const items = JSON.parse(fs.readFileSync(inPath, 'utf8'))
const browser = await chromium.launch({ headless: true })
const page = await browser.newPage()
const logs = []
page.on('console', (m) => { if (m.type() === 'error') logs.push(m.text()) })
page.on('pageerror', (e) => logs.push('pageerror: ' + e.message))
page.on('response', (r) => { if (r.status() >= 400) logs.push(r.status() + ' ' + r.url()) })
// A multi-user server asks who is there before it loads the app.
await page.addInitScript(() => { localStorage.setItem('Comfy.userId', 'parity') })
await page.goto(url)
try {
  await page.waitForFunction(() => window.app && window.app.graph && window.app.graphToPrompt,
    null, { timeout: Number(process.env.BOOT_MS || 120000) })
} catch (e) {
  console.log('the editor did not start:\n' + logs.slice(0, 40).join('\n'))
  process.exit(2)
}
await page.waitForTimeout(3000)   // extensions finish registering
const out = {}
for (const it of items) {
  try {
    out[it.id] = await page.evaluate(async (wf) => {
      await window.app.loadGraphData(structuredClone(wf), true, false, null, {
        showMissingNodesDialog: false, showMissingModelsDialog: false
      })
      const { output } = await window.app.graphToPrompt()
      return { output: JSON.parse(JSON.stringify(output)) }
    }, it.workflow)
  } catch (e) {
    out[it.id] = { error: String(e.message || e).slice(0, 500) }
  }
}
fs.writeFileSync(outPath, JSON.stringify(out))
fs.writeFileSync(outPath + '.log', logs.join('\n'))
await browser.close()
