# Demo Corpus (5 Short Documents)

This directory contains five short, original Markdown documents on distinct topics for quick local demos of ingestion, hybrid retrieval, and citation verification.

## Documents

1. `01_solar_energy.md` — Solar PV conversion, inverters, and grid battery storage.
2. `02_ocean_tides.md` — Gravitational drivers, lunar day, and spring vs. neap tides.
3. `03_sourdough_fermentation.md` — Wild yeast, lactic acid bacteria, and fermentation temperature.
4. `04_http_caching.md` — `Cache-Control`, `ETag` validation, and `304 Not Modified` responses.
5. `05_coffee_roasting.md` — Drying phase, Maillard reactions, first crack, and second crack.

## Example Questions

1. **Solar energy (`01_solar_energy.md`):** What is the typical round-trip storage efficiency for modern grid-scale batteries, and why are inverters needed?
2. **Ocean tides (`02_ocean_tides.md`):** What causes spring tides versus neap tides, and how long is a lunar day?
3. **Sourdough (`03_sourdough_fermentation.md`):** How does fermentation temperature affect lactic acid versus tangy flavor in sourdough?
4. **HTTP caching (`04_http_caching.md`):** Which header does a client send with a saved `ETag` to trigger a `304 Not Modified` response?
5. **Coffee roasting (`05_coffee_roasting.md`):** At what temperature range does first crack occur, and what happens during the Maillard reactions?

## Quick Ingestion Check

```bash
hybrid-rag ingest data/demo_corpus/01_solar_energy.md
```
