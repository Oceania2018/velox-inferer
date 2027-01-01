import { defineConfig } from 'vitepress'

const repo = 'https://github.com/Oceania2018/velox-inferer'
const base = '/velox-inferer/'

export default defineConfig({
  title: 'velox-inferer',
  description: 'Run Qwen models on a single consumer GPU behind an OpenAI-compatible API.',
  lang: 'en-US',
  base,
  cleanUrls: true,
  lastUpdated: true,
  srcExclude: ['README.md'],
  sitemap: { hostname: 'https://oceania2018.github.io/velox-inferer/' },
  head: [
    ['link', { rel: 'icon', type: 'image/svg+xml', href: `${base}logo.svg?v=2` }],
    ['meta', { name: 'theme-color', content: '#0f766e' }],
    ['meta', { property: 'og:type', content: 'website' }],
    ['meta', { property: 'og:title', content: 'velox-inferer documentation' }],
    ['meta', { property: 'og:description', content: 'Run Qwen models on a single consumer GPU behind an OpenAI-compatible API.' }],
  ],
  themeConfig: {
    logo: { src: '/logo.svg', alt: '' },
    search: { provider: 'local' },
    nav: [
      { text: 'Guide', link: '/guide/getting-started', activeMatch: '/guide/' },
      { text: 'API', link: '/api/overview', activeMatch: '/api/' },
      { text: 'Reference', link: '/reference/serve', activeMatch: '/reference/' },
      { text: 'Changes', link: '/changes' },
    ],
    sidebar: [
      {
        text: 'Get started',
        items: [
          { text: 'Quick start', link: '/guide/getting-started' },
          { text: 'Supported hardware', link: '/guide/hardware' },
          { text: 'Build from source', link: '/guide/build' },
        ],
      },
      {
        text: 'Run a server',
        items: [
          { text: 'Models and weights', link: '/guide/models' },
          { text: 'Memory and tuning', link: '/guide/tuning' },
          { text: 'Side models', link: '/guide/side-models' },
          { text: 'Operations', link: '/guide/operations' },
          { text: 'Troubleshooting', link: '/guide/troubleshooting' },
        ],
      },
      {
        text: 'API',
        items: [
          { text: 'Overview', link: '/api/overview' },
          { text: 'Chat completions', link: '/api/chat' },
          { text: 'System One decisions', link: '/api/systemone' },
          { text: 'Embeddings', link: '/api/embeddings' },
          { text: 'Vision tools', link: '/api/vision' },
          { text: 'Speech', link: '/api/speech' },
          { text: 'Reserved slots', link: '/api/slots' },
        ],
      },
      {
        text: 'Reference',
        items: [
          { text: 'velox serve flags', link: '/reference/serve' },
          { text: 'Command line', link: '/reference/cli' },
          { text: 'Environment variables', link: '/reference/environment' },
          { text: 'Performance', link: '/reference/performance' },
          { text: 'Accuracy', link: '/reference/accuracy' },
          { text: 'Changes', link: '/changes' },
        ],
      },
    ],
    socialLinks: [{ icon: 'github', link: repo }],
    editLink: { pattern: `${repo}/edit/main/website/:path`, text: 'Edit this page on GitHub' },
    outline: { level: [2, 3] },
  },
})
