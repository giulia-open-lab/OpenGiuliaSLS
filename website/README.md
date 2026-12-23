# Giulia documentation site

The source of <https://giulia-open-lab.github.io/OpenGiuliaSLS/>, built with [Astro](https://astro.build) and
[Starlight](https://starlight.astro.build). The workflow `.github/workflows/deploy-website.yml` builds it and publishes it
on GitHub Pages at every push to `main`.

## Work on it

Node 22 or newer and Python 3 are needed; the simulator and its environment are not.

```shell
cd website
npm ci
npm run dev        # http://localhost:4321/OpenGiuliaSLS/, reloads on every change
npm run build      # the static site, in dist/
npm run preview    # serves dist/
```

`npm run dev` and `npm run build` first run `scripts/gen_api.py`, which writes the API reference pages from the
docstrings of the code (`src/content/docs/api/`, not tracked). It parses the source with Python's `ast` module and
imports nothing, so it runs without the simulator's dependencies.

## Where things are

- `src/content/docs/`: the pages, in MDX. Links start with `/`; the base path is added at build time.
- `src/pages/index.astro` and `src/lib/home/story.js`: the home page and the script that draws its figures.
- `src/components/figures/`, `src/components/diagram/`, `src/components/scenes/`: charts, block diagrams and 3D scenes,
  drawn from the code in `src/lib/`.
- `src/data/`: the measured numbers the figures plot, as JSON.
- `src/styles/`: the theme (`theme.css`), the figures (`figures.css`) and the home page (`home.css`).

Every command and output shown on the site was run on a fresh clone; when a page changes, run it again before
publishing.
