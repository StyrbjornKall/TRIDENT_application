# CLAUDE.md

Guidance for working in this repo. (`.github/copilot-instructions.md` is an older, partly outdated
version of this — trust this file and the code where they differ.)

## What this is
A **Streamlit** web app serving the TRIDENT deep-learning models, which predict aquatic chemical
ecotoxicity from SMILES. Deployed as a Docker container at https://trident.serve.scilifelab.se/
(SciLifeLab Serve). **Inference/serving only** — training lives in
https://github.com/StyrbjornKall/TRIDENT. Two model generations are served side by side:

- **TRIDENT-1** — one model per species group (fish / invertebrates / algae), EC50/EC10.
- **TRIDENT-2** — one multimodal model for any species (NCBI taxid), all four endpoints
  (EC50/EC10/NOEC/LOEC) at once, with effect/route/lifestage/unit/duration as inputs.

## Commands
- Deps: **`uv`** only (`uv.lock` committed, Python pinned to 3.10). Add deps in `pyproject.toml`, then
  `uv sync`. Never bare `pip install`. Versions are pinned (torch 2.1.2, transformers 4.36.2,
  rdkit 2022.03.5, streamlit 1.61.1…) to match the model weights — don't bump casually.
- Run: `uv run streamlit run app.py` (always from repo root: data/model/CSS paths are relative).
- Docker: `docker build -t streamlit-app-trident-serve-v1 .`; `docker run -p 8501:8501 <image>`.
  Entrypoint `start-script.sh`. CI (`.github/workflows/build-docker.yml`) is manual
  (`workflow_dispatch`) build + Docker Hub push + GitHub release.
- **No test suite.** Validate by running the app and exercising the TRIDENT-1 and TRIDENT-2 pages
  (single SMILES + batch upload; `data/trident2/example_data/` has sample inputs).

## Layout
- `app.py` — entry point: page config, injects `styles.css`, `st.navigation([...], position="top")`
  with `st.Page` entries, calls `log_page_view`, `pg.run()`, footer. New page = module in `pages/`
  exposing `print_*_page()` + an `st.Page` in `app.py` (`pages/` is a plain package, not Streamlit's
  auto-discovery dir).
- `pages/` — `home`, `trident1_page`, `trident2_page`, `documentation`, `publications`,
  `space_page` (TRIDENT-1 chemical-space PCA/UMAP), `contact`.
- `src/analytics.py` — page-view logging to Supabase REST (`page_views` table) via `httpx`, fire-and-forget
  in a thread, only on actual page change (guarded by `_last_logged_page` since Streamlit reruns on
  every interaction). Needs `SUPABASE_URL`/`SUPABASE_KEY`; silently disabled if unset. Env is loaded
  from `ENV_FILE` (set in the Dockerfile to `$HOME/data/.env` on the mounted volume) else the local `.env`.
  (The old `streamlit-analytics2` approach is gone.)
- `src/custom_download_button.py` — shared download button used by both predict pages.
- `src/trident1/inference_utils/` — `TRIDENT_for_inference` (class; `predict_toxicity`),
  `model_utils` (`DNN_module`, `TRIDENT`), `pytorch_data_utils` (preprocessing, dataset, SMILES checks,
  training-data lookup), `plots_for_space`.
- `src/trident2/streamlit_inference.py` — **the only TRIDENT-2 module written for this app**: caching,
  species/route/lifestage option logic, `predict_toxicity()`.
- `src/trident2/inference/*` and `src/trident2/utils/*` — **copied wholesale from the separate
  `trident2_inference` repo**. Don't hand-edit for app needs; put app logic in `streamlit_inference.py`
  so a straight re-copy keeps working. (Some files, e.g. `build_inference_settings.py`, are build-time
  tooling that imports `trident2.*` and isn't used at runtime.) Depends on `loguru`.
- `data/trident1/` — training data / precomputed predictions & CLS embeddings (zipped pickles) for the
  space page and training-data lookups. `data/trident2/` — taxonomy/mapping JSONs + CSV (see below).
- `models/TRIDENT/*.pt` — TRIDENT-1 DNN-head weights per model version. `models/TRIDENT2/` — local HF
  checkpoint dir, **untracked** (large `pytorch_model.bin` is gitignored) and currently **not loaded
  by the code** (see TRIDENT-2 model loading).
- `scripts/` — offline data-prep, run manually, not part of the app:
  `generate_observation_counts.py` (→ `taxid2n_obs.json`, `species_group_unit_route_lifestage_n_obs.json`),
  `generate_permitted_route_lifestage_combinations.py` (→ `permitted_route_lifestage_combinations.json`),
  both read the preprocessed tox-data zip (default under `tmp/`, gitignored);
  `preprocessing_for_training_data_query.py` is a leftover notebook-style script with stale paths.
- `.streamlit/config.toml` (Nord-style light theme) + `styles.css` (custom CSS) define the look.

## Conventions & gotchas
- Imports go through the `src` package (`from src.trident2.streamlit_inference import ...`).
- Keep Streamlit caching: `@st.cache_resource` for models/tokenizers, `@st.cache_data` for lookup
  tables. Never load models per rerun.
- Session-state keys: TRIDENT-1 unprefixed (`batch`, `current_batch`, `example_mol`, `predict_all`,
  `return_cls_embeddings`); TRIDENT-2 must be prefixed `trident2_`. Check for collisions before adding.
- Batch upload accepts `.csv` (comma), `.txt` (tab), `.xlsx`; keep the three consistent. TRIDENT-2
  batch is **SMILES-only, one column** — species/effect/route/lifestage/unit apply to the whole batch.
  SMILES column name is normalised (`smiles`/`Smiles` → `SMILES`).
- Invalid SMILES must be handled gracefully (RDKit; rendering wrapped in try/except; TRIDENT-2 returns
  NaN predictions for them).
- Secrets (`.env`: `SUPABASE_URL`, `SUPABASE_KEY`, `TRIDENT2_UNRESTRICTED_OPTIONS`) are gitignored —
  never commit or print them.

## TRIDENT-1 specifics
- Model version = `<ENDPOINT>_<SPECIES>`; ENDPOINT ∈ {EC50, EC10, EC50EC10}, SPECIES ∈
  {fish, invertebrates, algae}. UI uses only the combined `EC50EC10` model.
- Transformer backbone is downloaded from HF Hub (`StyrbjornKall/<model_version>`); DNN head is read
  from `./models/TRIDENT/final_model_<version>_dnn_saved_weights.pt` (cwd-relative).
- Allowed effects/endpoints per version (`effectordering`/`endpointordering`) and one-hot lengths are
  **duplicated** in `pages/trident1_page.py` and `TRIDENT_for_inference.py` — change both.
- `predict_toxicity` needs `SMILES`, `exposure_duration` (hours; log10 internally), `endpoint`, `effect`;
  raises `RuntimeError` on an invalid endpoint/effect for the loaded model.
- Output convention: `predictions log10(mg/L)`.

## TRIDENT-2 specifics
- **Model loading**: `load_model_and_tokenizer()` calls `build_model_and_tokenizer(model_name=MODEL_REPO_ID)`
  with `MODEL_REPO_ID = "StyrbjornKall/TRIDENT_2"` — i.e. downloaded from the HF Hub with
  `trust_remote_code=True`, CPU only (optional `HF_ACCESS_TOKEN` env var). The local
  `models/TRIDENT2/...` checkpoint is an offline alternative (point `model_name` at its
  `*_hf_trident2` dir), not the current path.
- Inputs: **effect** (`VALID_EFFECTS`, 10), **administration route** (23, optional), **lifestage**
  (early/mid/adult, optional) become angle-bracket special tokens (`<MOR>`, `<oral>`) concatenated with
  SMILES — wrapping happens in `generate_inference_metadata()` (`preprocess_input.py`). Optional `None`
  skips the token. **Import these constants; don't duplicate lists.** `streamlit_inference.py` re-exports
  `EFFECT_OPTIONS`, `ADMINISTRATION_ROUTE_OPTIONS`, `ORGANISM_LIFESTAGE_OPTIONS` (with a `NOT_SPECIFIED`
  sentinel on the two optional ones).
- **Concentration unit** one-hot (`CONC_UNIT_ENCODING`, 14) + **duration-missing flag** (1) = 15-dim
  one-hot, matching the model config (`onehot_length: 15`, `with_duration_neuron: true`). Keep
  `preprocess_input.py` and the model config in sync. Duration is log10(hours); unknown duration →
  `duration_hours=None` (sentinel `1e-6` pre-log10) and the page's duration slider auto-disables with a
  caption when the species has no `assigned_acute_duration`.
- **Species data** (`data/trident2/`): `taxid2commonname/sciname/rank/parent/spgroup/n_obs.json`,
  `taxa_assigned_units_effects_durations_<date>.csv` (taxid → `species_group_corrected`,
  `assigned_acute_effect`, `assigned_conc_unit`, `assigned_acute_duration`; pre-fills defaults),
  `permitted_route_lifestage_combinations.json` (species → lifestage → routes with ≥5 training obs),
  `species_group_unit_route_lifestage_n_obs.json`, a Newick taxonomy tree. `load_species_options()`
  lists every taxid in `NCBI_rank_species` of the CSV (labels tolerate missing names, always include
  `[taxid N]`) **sorted by training-observation count desc**, then latin name. Page also has a
  species-group filter (`ALL_SPECIES_GROUPS`).
- **Route/lifestage dropdowns** are limited to the ≥5-observation allowlist, except when env
  `TRIDENT2_UNRESTRICTED_OPTIONS` is `1/true/yes` (local dev; unset in deployment).
- **Output** of `predict_toxicity()`: metadata columns (species names/taxid/group, effect, route,
  lifestage, unit, duration, both training-observation counts) → all four `"{EP} log10({unit})"` columns
  → all four `"{EP} ({unit})"` columns (`10**x`). Preserve this ordering if extending. Model output is
  assumed log10 in the user-selected unit.
- **Prediction reliability**: `src/trident2/reliability.py` wraps the `TRIDENT_2_reliability` package (git dependency
  pinned to a tag in `pyproject.toml`; the tag's index must match the served model, final model `cn510alz` epoch 70 —
  bump both together). `predict_toxicity(with_reliability=True)` takes the CLS embeddings from `predict()` and appends
  reliability columns **after** the linear columns (4 badge columns `"{EP} reliability"` + detail columns; card payloads in
  `df.attrs["reliability_payloads"]`). The page shows only badges (+ HTML card for a single SMILES) and puts all columns in the
  CSV/XLSX downloads. Species with 0 training obs get "Not available" (the package forbids unseen-species estimates).
  Data (~330 MB fp16) is baked into the Docker image via `python -m trident_2_reliability fetch`
  (`TRIDENT_2_RELIABILITY_DATA`); locally it downloads to `~/.cache/trident_2_reliability/`. Loaded once via
  `st.cache_resource` with `warm=True` (~3 GB peak RSS together with the model, ~50 s load) — check the Serve memory limit.
  If the package/data fail to load, predictions still work without reliability. The Dockerfile needs `git` for the dependency.
- Explicit scope decision: **no** CLS-embedding / PCA / UMAP / training-data-lookup features for
  TRIDENT-2 — don't add unprompted.
- When the training data are refreshed, regenerate the JSON/CSV in `data/trident2/` with the `scripts/`
  and update the date-stamped filename constants in `streamlit_inference.py`.
