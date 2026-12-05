/// <reference types="vite/client" />

interface ImportMetaEnv {
  /** Origin of the API when the site is hosted separately (e.g. GitHub Pages); empty means same origin. */
  readonly VITE_API_BASE?: string
}

interface ImportMeta {
  readonly env: ImportMetaEnv
}
