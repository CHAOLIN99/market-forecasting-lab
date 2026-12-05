import { defineConfig, devices } from '@playwright/test'

// Two modes:
// - default: builds nothing itself; serves the built site (vite preview) against tests/e2e_api.py,
//   the real API code with synthetic prices, so results do not depend on the network.
// - E2E_BASE_URL set: smoke-tests a deployed site (after a merge) with live data; no local servers.
const live = process.env.E2E_BASE_URL
const apiPort = 8765
const sitePort = 4321
const python = process.env.E2E_PYTHON ?? '.venv/bin/python' // relative to the repo root (the API server's cwd)

export default defineConfig({
  testDir: './e2e',
  testMatch: live ? 'live.spec.ts' : 'site.spec.ts',
  fullyParallel: true,
  forbidOnly: !!process.env.CI,
  retries: process.env.CI ? 1 : 0,
  reporter: process.env.CI ? [['github'], ['html', { open: 'never' }]] : 'list',
  // A sleeping free-tier API can take a minute to wake up.
  timeout: live ? 180_000 : 30_000,
  use: {
    baseURL: live ?? `http://127.0.0.1:${sitePort}/`,
    trace: 'retain-on-failure',
  },
  projects: [
    { name: 'desktop', use: { ...devices['Desktop Chrome'] } },
    { name: 'mobile', use: { ...devices['Pixel 7'] } },
  ],
  webServer: live
    ? undefined
    : [
        {
          command: `"${python}" -m tests.e2e_api`,
          cwd: '..',
          env: { E2E_API_PORT: String(apiPort), RATE_LIMIT_PER_MIN: '0' },
          url: `http://127.0.0.1:${apiPort}/api/health`,
          reuseExistingServer: false,
        },
        {
          command: `npx vite preview --host 127.0.0.1 --port ${sitePort} --strictPort`,
          env: { API_PROXY: `http://127.0.0.1:${apiPort}` },
          url: `http://127.0.0.1:${sitePort}/`,
          reuseExistingServer: false,
        },
      ],
})
