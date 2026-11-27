# Dispersion Toolkit

Open tools from **Saltuarius**, a research project by [Poke the Box Ventures](https://www.pokethebox.com) on generative world models for environmental prediction: AI systems that learn how the physical world behaves (wind, dust, emissions) well enough to forecast it live.

Our first application, **Vivarium**, forecasts how dust spreads around open-cut mines. We compiled the US EPA's regulatory dispersion model, AERMOD, ran it to make training data, and trained a neural operator to reproduce it. The result answers in about 30 ms instead of minutes, which makes live forecasts, "what if" sweeps and uncertainty ranges practical on a dashboard. Vivarium itself is private. This repo holds the physics groundwork underneath it, the parts we think are useful to anyone working on air quality or physics-informed ML.

## What's here

| Part | What it does |
|---|---|
| `simulators/aermod_build/`, `simulators/aermet_build/` | Scripts that download EPA's public Fortran source for **AERMOD and AERMET** and compile native Linux binaries with gfortran. EPA ships Windows binaries only. Our Linux build reproduces EPA's official reference case to 5 decimal places in every results table, across a full year of hourly data. |
| `simulators/aermod_runner.py` | Writes AERMOD input files, runs the binary and parses the output back into Python. |
| `simulators/gaussian_plume.py` | A fast, closed-form Gaussian plume model (Pasquill-Gifford dispersion coefficients, AERMOD's calm-wind floor). Much faster than AERMOD, for quick iteration and synthetic data. |
| `benchmark/` | Repeatable checks of both models against **real field measurements** from EPA's public AERMOD evaluation database, with stored results in `benchmark/results/`. |
| `data/raw/*/download_*.py` | Download scripts for the EPA evaluation datasets and for public Australian air-quality monitoring data (NSW, Queensland and Victoria EPA). |
| `tests/` | 67 automated tests covering the plume model and the AERMOD runner. |

## Results against real measurements

Every number below comes from a script in `benchmark/` and a JSON file in `benchmark/results/`.

**Project Prairie Grass** (Nebraska, 1956; 212 measured concentrations, every input known exactly):

| Model | Pearson r | Median predicted / observed |
|---|---|---|
| EPA's own official AERMOD run | 0.975 | 0.88 |
| Our AERMOD + AERMET, built from source and run end to end | 0.923 | 0.83 |
| Fast Gaussian plume model | 0.872 | 0.77 |

**Kincaid Power Station** (Illinois, 1980; 49,804 hourly SO₂ readings from a tall stack): the fast plume model has **no skill** here (r ≈ 0, even with Briggs plume rise added), and even AERMOD reaches only r = 0.19. We publish this on purpose. Tall buoyant stacks are outside what a simple plume model handles, and it marks where the fast model should not be trusted.

We decide pass/fail thresholds before each run, and we report the failures as well as the passes.

## Running it

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q                                   # runs the test suite

python data/raw/prairie_grass/download_prairie_grass.py
python benchmark/prairie_grass_benchmark.py           # fast model + EPA's AERMOD vs the field data

bash simulators/aermod_build/build_aermod.sh          # Linux, needs gfortran, curl, unzip
bash simulators/aermet_build/build_aermet.sh
python benchmark/prairie_grass_own_aermod_verification.py
```

Some code comments refer to internal Vivarium reports (`docs/...`). Those reports are not public.

## Credits

Built by the Saltuarius research team at Poke the Box Ventures, led by Duy Le (head of research), 2026.
AERMOD and AERMET are developed by the US EPA and are in the public domain. The evaluation datasets come from EPA's SCRAM archive.

## Licence

MIT. See `LICENSE`.
