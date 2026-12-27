// Run against the generated standalone demo only. No server or transaction data needed.
const assert = require('node:assert/strict');
const {pathToFileURL} = require('node:url');
const {resolve} = require('node:path');
const {chromium} = require('playwright');

async function verify(browser, width) {
  const page = await browser.newPage({viewport: {width, height: 810}, reducedMotion: 'reduce'});
  const failures = [];
  page.on('pageerror', error => failures.push(error.message));
  page.on('request', request => {
    if (/^https?:/.test(request.url())) failures.push('Unexpected network request');
  });
  page.setDefaultTimeout(4000);
  await page.goto(pathToFileURL(resolve(process.argv[2] || '.qa/Kart.html')).href);
  const story = page.frameLocator('#storyFrame');
  const click = selector => page.locator(selector).click();
  const text = selector => page.locator(selector).innerText();
  const tx = selector => page.locator(selector).getAttribute('data-tx');
  const tab = async view => {
    await click('[data-view="' + view + '"]');
    await page.waitForSelector('[data-view="' + view + '"][aria-pressed=true]');
  };
  const threshold = async target => {
    const level = Number(await text('#level'));
    for (let n = 0; n < Math.abs(target - level); n++) {
      await page.locator('.threshold').press(target > level ? 'ArrowUp' : 'ArrowDown');
    }
    assert.equal(await text('#level'), String(target));
  };

  await story.locator('#start [data-pick="0"]').click();
  await story.locator('#end [data-pick="1"]').click();
  await story.locator('#known').click();
  assert.match(await story.locator('#outcome').innerText(), /73 puan.*6 alarm/);
  await story.locator('#end [data-open-desk]').click();
  assert.equal(await text('#count'), '7');
  assert.equal(await page.locator('[data-score]').count(), 30);
  await tab('A');
  assert.equal(await page.locator('[data-row="0"]').getAttribute('data-status'), '1');
  await click('#filter');
  assert.equal(await page.locator('[data-row]').count(), 6);
  assert.match(await text('#filter'), /7$/);
  await click('#filter');
  assert.equal(await page.locator('[data-row]').count(), 7);
  await click('[data-row="4"]');
  const chosen = await tx('[data-row="4"]');
  await tab('C');
  assert.equal(await tx('.ticket'), chosen);
  await click('#skip');
  const next = await tx('.ticket');
  assert.notEqual(next, chosen);
  await tab('A');
  assert.equal(await tx('[data-row][aria-pressed=true]'), next);
  await click('[data-mark="0"]');
  await tab('B');
  await threshold(99);
  assert.equal(await text('#count'), '0');
  await click('#lang');
  await click('#theme');
  await click('#storyBack');
  await story.locator('html.light[lang=en]').waitFor();
  assert.equal(await story.locator('#firstCall').innerText(), 'Clear');
  await story.locator('[data-open-desk]').first().click();
  assert.equal(await text('#level'), '99');
  assert.equal(await text('#count'), '0');
  await threshold(98);
  await tab('C');
  await click('#reset');
  await tab('B');
  await threshold(75);
  await tab('A');
  // The reset applied to the one transaction at 98, not the one below it.
  assert.equal(await page.locator('[data-row="0"]').getAttribute('data-status'), 'pending');
  assert.equal(await page.locator('[data-row][data-tx="' + next + '"]').getAttribute('data-status'), '0');
  await tab('B');
  await threshold(0);
  await tab('A');
  assert.equal(await page.locator('[data-row]').count(), 30);
  assert.equal(await page.evaluate(() => document.documentElement.scrollWidth), width);
  assert.deepEqual(failures, []);
  await page.close();
  console.log(width + 'px OK');
}

(async () => {
  const browser = await chromium.launch(process.platform === 'win32' ? {channel: 'msedge'} : {});
  try {
    for (const width of [360, 1280]) await verify(browser, width);
  } finally {
    await browser.close();
  }
})().catch(error => { console.error(error); process.exitCode = 1; });
