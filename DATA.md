# Data

This repository does **not** redistribute any dataset. Both datasets used by the
code are public research data; download them from the original provider and
follow the provider's terms.

## Directory layout

```text
data/
├── raw/                              # original downloads (git-ignored)
│   ├── swissmetro.dat
│   └── lpmc.dat
└── processed/                        # derived tables (git-ignored)
    └── swissmetro_output/
        ├── swissmetro_cleaned.csv
        ├── swissmetro_pilot_ga0.csv
        ├── swissmetro_summary.json
        ├── pilot_mnl_metrics.json
        ├── pilot_mnl_test_predictions.csv
        ├── jev_pilot_test_inputs.jsonl
        └── jev_pilot_test_labels.csv
```

The generated `tasks/`, `runs/`, and `results/` directories are also git-ignored.
They are safe to regenerate; none of them is needed to install or run the tests.

## Download

```bash
mkdir -p data/raw
curl -L -o data/raw/swissmetro.dat https://transp-or.epfl.ch/data/swissmetro.dat
curl -L -o data/raw/lpmc.dat       https://transp-or.epfl.ch/data/lpmc.dat
```

Source page for both files and their codebooks:
<https://transp-or.epfl.ch/biogeme-3.2.8/data.html>

## Swissmetro

- **File:** `data/raw/swissmetro.dat` (tab-separated, one header row).
- **Size:** 10,719 valid choice rows from 1,191 respondents; each respondent
  answers up to nine stated-preference scenarios.
- **Task:** choose between train, Swissmetro, and car for a hypothetical
  intercity trip. Car may be unavailable (`CAR_AV=0`); the task builder then
  removes car from the choice set rather than assigning it zero time/cost.
- **Codebook:** <https://transp-or.epfl.ch/documents/technicalReports/CS_SwissmetroDescription.pdf>
- **Citation:** Bierlaire, M., Axhausen, K. W., & Abay, G. (2001). *The
  acceptance of modal innovation: The case of Swissmetro.*
- **Local checksum (SHA-256):**
  `27432693cf052985d79a950b4b888be3efca798fc89b0d3ffefe40608ede00f2`

The preprocessing script drops unknown choices (`CHOICE=0`), maps the coded
attributes to English descriptions, keeps the observed choice out of the API
payload, and creates a deterministic 60/20/20 respondent-level split
(`seed=42`):

```bash
python scripts/prepare_swissmetro.py \
    --input data/raw/swissmetro.dat \
    --output data/processed/swissmetro_output
```

`swissmetro_pilot_ga0.csv` excludes annual-pass holders (`GA=1`) because their
recorded fares may be annual ticket values rather than trip-level marginal
fares. The open-source pipeline follows that restriction for the pilot; the
`ga_fare_interpretation_warning` column is retained in the cleaned file for
future work.

## London Passenger Mode Choice (LPMC)

- **File:** `data/raw/lpmc.dat` (tab-separated, one header row).
- **Coverage:** 81,086 trips from the London Travel Demand Survey, April 2012 –
  March 2015; 31,954 travellers in 17,616 households.
- **Task:** choose among walk, cycle, public transport, and car. All four
  alternatives are kept as recorded. Do not prune the choice set with driving
  licence or household car-ownership flags: the codebook and data contain car
  trips by travellers without a licence or household car (passengers and
  definitional effects), so such pruning would misstate the choice set.
- **Codebook:** <https://transp-or.epfl.ch/documents/technicalReports/CS_LPMC.pdf>
- **Citation:** Hillel, T., Elshafie, M. Z., & Jin, Y. (2018). *Recreating
  passenger mode choice-sets for transport simulation: A case study of London,
  UK.*
- **Local checksum (SHA-256):**
  `033b9eda6742ffa40716bcc4c32bf05cf3a9787058fb8335b65468ac48455338`

`src/build_tasks_lpmc.py` uses a temporal holdout with traveller-disjoint splits:

- `test` = travel year 2014–15;
- `train` / `valid` = 2012–13, split 80/20 by `person_id`
  (`household_id` + `person_n`), `seed=42`;
- the builder asserts that no traveller appears in more than one split.

```bash
python src/build_tasks_lpmc.py --preset all
```

Canonical outputs are `tasks/lpmc_test_bundle_main.jsonl`,
`tasks/lpmc_test_bundle_extra.jsonl`, and `tasks/lpmc_valid_bundle.jsonl`, with
a `*_manifest.json` next to each file.

## Privacy and disclosure

Both datasets are public, de-identified survey/travel-diary data. They contain no
names, addresses, or contact details. The code sends only the fields listed in
each task's `state` and question `criteria` to the API; observed choices are kept
in `meta` and are never part of the request payload.

API provider terms, retention policies, and prices are outside the scope of this
license. Check the provider documentation before sending any data, and never
commit `.env` or raw provider responses (`runs/*/responses.jsonl`).
