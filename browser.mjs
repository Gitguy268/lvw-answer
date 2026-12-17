// Run from the LvW-Answer directory with Webia's local test dependencies installed.
import {readFileSync, writeFileSync} from 'node:fs'
import {resolve} from 'node:path'
import {spawn} from 'node:child_process'
import {setTimeout as delay} from 'node:timers/promises'
import assert from 'node:assert/strict'
const webia = resolve(process.env.WEBIA ?? '/Volumes/SDrive/pro/webia-answer')
const {chromium} = await import(webia + '/tests/e2e/node_modules/playwright/index.mjs')
const gate = readFileSync('private/gate.jsonl', 'utf8').trim().split('\n').map(s=>JSON.parse(s))
const suffix=process.env.LVW_SUFFIX ?? ''
const file = resolve(`private/release${suffix}/gguf/LvW-Answer-${suffix.slice(1)||'0.8B'}-Q4_K_M.gguf`)
const server = spawn('private/webia-serve', ['-root', webia, '-no-open', '-port', '17377'], {stdio:'inherit'})
let browser
try {
  await delay(800)
  browser = await chromium.launch({args:['--enable-unsafe-webgpu','--use-angle=metal']})
  const page = await browser.newPage()
  page.on('pageerror', console.error)
  await page.route('**/api/retrofind', r=>r.fulfill({json:{results:gate[0].results}}))
  await page.goto('http://127.0.0.1:17377')
  await page.waitForFunction(()=>!document.querySelector('#tool option[value=answer]').disabled)
  await page.click('#open-models')
  const chooser=page.waitForEvent('filechooser')
  await page.click('#open-gguf')
  await (await chooser).setFiles(file)
  await page.waitForSelector('#models',{state:'hidden'})
  await page.selectOption('#tool','answer')
  await page.fill('#q',gate[0].question)
  await page.press('#q','Enter')
  await page.waitForSelector('.msg.assistant .tools',{timeout:240000})
  const error = await page.locator('.msg.assistant .error').allTextContents()
  assert.deepEqual(error,[])
  assert.equal(await page.locator('.sources li').count(),gate[0].results.length)
  const data = await page.evaluate(async rows=>{
    const llm=await import('/lib/engines/llm.js')
    const {answerPrompt}=await import('/lib/answer.js')
    const timings=[]
    for(const row of rows) {
      let start,first,end
      const messages=[{role:'user',content:answerPrompt(row.question,row.results)}]
      const text=await llm.chat({messages,temperature:0,maxTokens:64,onText:chunk=>{
        end=performance.now()
        if(start===undefined){start=end; first=chunk}
      }})
      timings.push({first,text,ms:end-start})
    }
    return {backend:llm.loaded().backend,timings}
  },gate.slice(1,11))
  console.log(data)
  writeFileSync(`private/browser${suffix}.json`,JSON.stringify(data,null,2))
} finally {
  await browser?.close()
  server.kill()
}
