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

`changes.md` has one section per version, written for users; the root `CHANGES.md` has one entry per
pull request. A pull request that changes the version adds the section, and a new tag or release on
GitHub is linked in the table at the top.

A pull request that changes a flag, an endpoint or a default updates the matching page here.
