import { expect, test } from '@playwright/test'

// Smoke test of the deployed site (E2E_BASE_URL) with live prices: pages render and the API answers.
// Exact numbers change daily, so only structure is checked.
test('deployed home page loads', async ({ page }) => {
  await page.goto('./')
  await expect(page.getByRole('heading', { level: 1 })).toBeVisible()
  await expect(page.getByLabel('Which company are you curious about?')).toBeVisible()
})

test('deployed stock page loads live data', async ({ page }) => {
  await page.goto('./#/stock/SPY')
  await expect(page.getByRole('heading', { name: 'At a glance' })).toBeVisible({ timeout: 150_000 })
  await expect(page.locator('.chart-card canvas').first()).toBeVisible()
  await expect(page.getByRole('heading', { name: 'How risky is it?' })).toBeVisible()
})

test('deployed learn page loads', async ({ page }) => {
  await page.goto('./#/learn')
  await expect(page.getByRole('heading', { level: 1 })).toHaveText('Learn the basics')
})
