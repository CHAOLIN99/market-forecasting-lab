import { expect, test, type Page } from '@playwright/test'

// Runs against tests/e2e_api.py (synthetic prices). Each test fails on any console error.
let errors: string[] = []
test.beforeEach(({ page }) => {
  errors = []
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text())
  })
  page.on('pageerror', (e) => errors.push(e.message))
})
test.afterEach(() => {
  expect(errors).toEqual([])
})

async function noAdviceWords(page: Page) {
  // The site gives odds and history, never trading instructions (CLAUDE.md, Candle Compass frontend).
  await expect(page.locator('main')).not.toContainText(/\b(BUY|SELL|HOLD)\b/)
}

test('home page offers search and examples', async ({ page }) => {
  await page.goto('./')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Understand a stock before you buy it.')
  await expect(page.getByLabel('Which company are you curious about?')).toBeVisible()
  await expect(page.locator('.quick a.example').first()).toBeVisible()
  await noAdviceWords(page)
})

test('favicon link returns HTTP 200', async ({ page, request }) => {
  await page.goto('./')
  const href = await page.locator('link[rel="icon"]').first().getAttribute('href')
  expect(href).toBeTruthy()
  const res = await request.get(new URL(href!, page.url()).toString())
  expect(res.status()).toBe(200)
})

test('searching by name opens the stock page', async ({ page }) => {
  await page.goto('./')
  await page.getByLabel('Which company are you curious about?').fill('apple')
  await page.getByRole('option', { name: /AAPL/ }).click()
  await expect(page).toHaveURL(/#\/stock\/AAPL$/)
  await expect(page.getByRole('heading', { name: 'At a glance' })).toBeVisible()
})

test('stock page shows the chart, risk and odds', async ({ page }) => {
  await page.goto('./#/stock/AAPL')
  await expect(page.getByRole('heading', { name: 'At a glance' })).toBeVisible()
  await expect(page.getByRole('heading', { name: 'Price chart' })).toBeVisible()
  await expect(page.locator('.chart-card canvas').first()).toBeVisible()
  await expect(page.getByRole('heading', { name: 'How risky is it?' })).toBeVisible()
  await expect(page.locator('#odds-title')).toBeVisible()
  // Odds cover 1 month and 3 months (scoped: the model card has the same control).
  const horizons = page.locator('.odds-card').getByRole('group', { name: 'Time horizon' })
  await expect(horizons.getByRole('button')).toHaveText(['1 month', '3 months'])
  // Covered stub model: normal-odds test check under the headline (bin 60–65% → 51%).
  await expect(page.locator('.odds-card .test-check')).toContainText(/Test check: from 2022 to Dec 2026/)
  await expect(page.locator('.odds-card .test-check')).toContainText(/when the normal odds were 60%–65%/)
  await expect(page.locator('.odds-card .test-check')).toContainText(/51% of the time/)
  // The volatility ratio comes from the API and reads the same in both places it appears.
  const ratio = (await page.locator('.glance').innerText()).match(/(\d+\.\d)×/)?.[1]
  expect(ratio).toBeDefined()
  await expect(page.locator('section[aria-labelledby="risk-title"]')).toContainText(`${ratio}×`)
  await noAdviceWords(page)
})

const WAKING_UP = /taking longer than usual/

test('stock page shows a waking-up note when the API is slow', async ({ page }) => {
  await page.route('**/api/analyze/**', async (route) => {
    await new Promise((r) => setTimeout(r, 5000))
    await route.continue()
  })
  await page.goto('./#/stock/AAPL')
  const status = page.getByRole('status')
  await expect(status).toContainText(WAKING_UP, { timeout: 8000 })
  await expect(page.getByRole('heading', { name: 'Price chart' })).toBeVisible({ timeout: 15000 })
  await expect(page.locator('main')).not.toContainText(WAKING_UP)
})

test('stock page does not show the waking-up note on a normal load', async ({ page }) => {
  await page.goto('./#/stock/AAPL')
  await expect(page.getByRole('heading', { name: 'At a glance' })).toBeVisible()
  await expect(page.locator('main')).not.toContainText(WAKING_UP)
})

test('compare page shows a waking-up note when the API is slow', async ({ page }) => {
  await page.route('**/api/compare**', async (route) => {
    await new Promise((r) => setTimeout(r, 5000))
    await route.continue()
  })
  await page.goto('./#/compare')
  const status = page.getByRole('status')
  await expect(status).toContainText(WAKING_UP, { timeout: 8000 })
  await expect(page.getByRole('heading', { name: 'Who moves with whom' })).toBeVisible({ timeout: 15000 })
  await expect(page.locator('main')).not.toContainText(WAKING_UP)
})

test('the benchmark is not compared with itself', async ({ page }) => {
  await page.goto('./#/stock/SPY')
  await expect(page.getByRole('heading', { name: 'How risky is it?' })).toBeVisible()
  await expect(page.locator('main')).not.toContainText('as much as the')
})

test('an unknown ticker shows an error with a way back', async ({ page }) => {
  await page.goto('./#/stock/NOPE')
  const alert = page.getByRole('alert')
  await expect(alert).toContainText("Couldn't load NOPE")
  await expect(alert.getByRole('button', { name: 'Try again' })).toBeVisible()
  // The 404 from the API is expected here; it is not a page bug.
  errors = errors.filter((e) => !/404/.test(e))
})

test('saving a stock adds it to the compare page', async ({ page }) => {
  await page.goto('./#/stock/KO')
  await page.getByRole('button', { name: /Save to my list/ }).click()
  await page.goto('./#/compare')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Compare my list')
  await expect(page.getByRole('heading', { name: 'Who moves with whom' })).toBeVisible()
  await expect(page.locator('main')).toContainText('KO')
})

test('learn page explains the basics', async ({ page }) => {
  await page.goto('./#/learn')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Learn the basics')
  await expect(page.getByRole('heading', { name: '1. What is a stock?' })).toBeVisible()
  await expect(page.getByRole('heading', { name: "5. What this site can't do" })).toBeVisible()
  await noAdviceWords(page)
})

const VIEWPORTS = [
  { width: 320, height: 700 },
  { width: 375, height: 812 },
  { width: 768, height: 1024 },
  { width: 1280, height: 800 },
] as const

const ROUTES = [
  { path: '#/stock/AAPL', ready: 'At a glance' },
  { path: '#/compare', ready: 'Compare my list' },
  { path: '#/learn', ready: 'Learn the basics' },
] as const

for (const vp of VIEWPORTS) {
  test.describe(`${vp.width}×${vp.height}`, () => {
    // isMobile makes (pointer: coarse) match so the 44px touch CSS applies.
    test.use({ viewport: vp, hasTouch: true, isMobile: true })

    test.beforeEach(async ({ page }) => {
      await page.addInitScript(() => {
        localStorage.setItem(
          'cc.watchlist.v1',
          JSON.stringify(['SPY', 'AAPL', 'MSFT', 'NVDA', 'KO', 'JNJ', 'XOM', 'JPM']),
        )
      })
    })

    for (const route of ROUTES) {
      test(`${route.path} stays within the viewport`, async ({ page }) => {
        await page.goto(`./${route.path}`)
        await expect(page.getByRole('heading', { name: route.ready })).toBeVisible()
        const fits = await page.evaluate(
          'document.documentElement.scrollWidth <= document.documentElement.clientWidth',
        )
        expect(fits).toBe(true)

        if (vp.width === 768) {
          await expect(page.locator('.watchlist ul')).toHaveCSS('flex-direction', 'row')
        }
      })
    }

    test('touch targets are at least 44px tall', async ({ page }) => {
      await page.goto('./#/stock/AAPL')
      await expect(page.getByRole('heading', { name: 'Price chart' })).toBeVisible()
      const removeBox = await page.locator('.watchlist li .icon-btn').first().boundingBox()
      const rangeBox = await page.getByRole('group', { name: 'Time range' }).getByRole('button').first().boundingBox()
      expect(removeBox).toBeTruthy()
      expect(rangeBox).toBeTruthy()
      expect(removeBox!.height).toBeGreaterThanOrEqual(44)
      expect(rangeBox!.height).toBeGreaterThanOrEqual(44)
    })

    // Phone-only: the theme-row and truncated-label fixes are for narrow touch layouts.
    if (vp.width === 320 || vp.width === 375) {
      test('theme button stays on the brand row', async ({ page }) => {
        await page.goto('./#/stock/AAPL')
        await expect(page.getByRole('heading', { name: 'At a glance' })).toBeVisible()
        const brandEl = page.locator('.brand')
        const themeEl = page.locator('.theme-toggle')
        await expect(brandEl).toBeVisible()
        await expect(themeEl).toBeVisible()
        const brand = await brandEl.boundingBox()
        const theme = await themeEl.boundingBox()
        expect(brand).toBeTruthy()
        expect(theme).toBeTruthy()
        expect(Math.abs(theme!.y - brand!.y)).toBeLessThanOrEqual(4)
      })

      test('no up/down label is cut off', async ({ page }) => {
        await page.goto('./#/stock/AAPL')
        const model = page.locator('.model-card')
        await expect(model).toBeVisible()

        async function assertLabelsVisible() {
          const labels = model.locator('.split-labels span')
          await expect(labels).toHaveCount(2)
          for (let i = 0; i < 2; i++) {
            const label = labels.nth(i)
            const fits = await label.evaluate((el) => el.scrollWidth <= el.clientWidth)
            expect(fits).toBe(true)
            await expect(label).toHaveText(/\d+%/)
          }
        }

        await assertLabelsVisible()
        await model.getByRole('button', { name: '3 months' }).click()
        await assertLabelsVisible()
      })
    }
  })
}
