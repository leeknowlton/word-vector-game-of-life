# Word Vector Game of Life

Conway's Game of Life, but each cell holds a word from GloVe's embedding space.

Cells evolve by vector arithmetic instead of averaging:

- **Survival** (2–3 neighbors): `self + (furthest_neighbor - nearest_neighbor)` — the contrast between your neighbors pushes you somewhere new.
- **Birth** (exactly 3 neighbors): `A + B - C` where C is the semantic outlier — the same analogy math that makes *king - man + woman = queen*.

After each step, the resulting vector snaps to the nearest real word.

## How it works

- **20,000 words** from GloVe (50-dimensional embeddings)
- **IVF index** — vocabulary pre-clustered into 128 groups via k-means. Each nearest-word query scans only the top 3 clusters (~470 words) instead of all 20k.
- **Lazy loading** — cluster files fetch on demand via JSONP-style script injection, so the initial page weight stays small.
- **Semantic coloring** — each word's color projects onto three anchor axes: fire↔ice (hue), light↔dark (lightness), sky↔earth (saturation).

## Run it

Just open `word-life.html` in a browser.

If cluster lazy-loading fails due to `file://` restrictions, serve locally:

```bash
python3 -m http.server 8765
# then open http://localhost:8765/word-life.html
```

## Rebuild the vocabulary

`build_ivf.py` downloads GloVe and regenerates the cluster index. Requires `gensim`, `numpy`, `scikit-learn`.

## Presets

The classic Game of Life patterns, each seeded with thematically chosen words:

- **Gosper Gun** — infinite glider emission (machinery/forge words)
- **Pulsar** — period-3 oscillator (rhythm words)
- **Pentadecathlon** — period-15 oscillator (cycle words)
- **Spaceship (LWSS)** — eastward glider (voyage words)
- **Diehard** — lives 130 generations, then vanishes (decay words)
- **Acorn** — 7 cells, 5,206 generations of chaos
- **R-pentomino** — 5 cells, 1,100 generations
