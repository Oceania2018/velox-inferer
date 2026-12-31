# User documentation site

The source of <https://oceania2018.github.io/velox-inferer/>, built with
[VitePress](https://vitepress.dev). Pages here are for people who run velox or call its API; notes
for contributors stay in [`docs/`](../docs).

```bash
cd website
npm ci
npm run dev      # live preview
npm run build    # fails on dead links
```

`.github/workflows/website.yml` builds the site on pull requests that touch `website/` and
publishes it on every push to `main` that does.

A pull request that changes a flag, an endpoint or a default updates the matching page here.
