# Gaia DR4 pre-registration: deviations log

Record: 10.5281/zenodo.24370371 (`record_sha256` 945306f9…), registered commit b30a7e9 (v0.7.0).
Every change after registration that touches the registered files, the analysis or the selection
goes here, with its date, reason and effect, before the results are read. "No effect" means the
registered method, selection and predictions are unchanged.

`sds check-preregistration docs/preregistration/preregistration_gaia_dr4.json` at a later commit lists
the registered files that changed; each must have an entry below.

## Changes to registered files

| # | Date | File | Change | Reason | Effect |
|---|---|---|---|---|---|
| D1 | 2026-11-19 | `tools/preregister_gaia_dr4.py` | File hashes read CRLF as LF; the docstring names the deposit's DOI (commit "Pre-registration: hash files as git stores them") | 0.7.0 hashed Windows checkouts byte for byte, so a record made on Windows failed verification elsewhere | No effect. The deposited record was made on Linux; its hashes are the LF ones, which the new function reproduces on every system |
| D2 | 2026-11-19 | `scidatasim/experiments/astrometry/__init__.py` | Two docstring lines naming the new modules `dr4` and `dr4_analysis` | Documentation | No effect: no code changed |

The method files `model.py`, `fit.py`, `epochs.py` and `logic.py` and `tools/check_astrometry_detection.py` are unchanged since registration.

## Code written after the record

The fetch and analysis were written after the record (commit "Gaia DR4: fetch and analysis as pre-registered", 19 November 2026): `scidatasim/experiments/astrometry/dr4.py`, `dr4_analysis.py`, `tools/gaia_dr4_fetch.py`, `tools/gaia_dr4_analyze.py`. They call the registered functions (`fit.detect`, `fit.orbit_noncentrality`, `fit.excess_noise`, `epochs.source_epochs`) unchanged. They fix choices the record left open (`dr4.CHOICES`, also printed in every report):

| Choice | Fixed as |
|---|---|
| Seeds of the H1 null replicates | `numpy.random.default_rng(400000 + control index)`, replicates drawn in order |
| Injected orbits (H3, H4) | `AstrometricBinaryExperiment({"seed": 300000 + control index, "companion": True})` with its defaults: period 20–2000 d log-uniform, a0 0.06–2 mas log-uniform, e < 0.7, isotropic orientation |
| DR3 orbits on the DR4 time axis (H5) | DR3 Thiele–Innes A, B, F, G, period and eccentricity as published; `t_periastron` moved from J2016.0 to J2017.5 (−547.875 d) |
| DR3–DR4 match | `gaiadr4.dr3_neighbourhood`: the DR4 source nearest each DR3 source with \|ΔG\| < 0.5 |
| H5 final period | `fit.detect`'s `period_best` (the Keplerian period when detected, else the periodogram peak) |
| H3 test bins | Only non-centrality bins with at least 30 injections are tested; a hypothesis with no testable bin is reported "not tested" |
| H4 test | Exact one-sided McNemar (binomial) on the discordant pairs, p < 0.05 |
| H2 fallback groups | Companions take the scale factor of their G bin, from DR4 `gaia_source.phot_g_mean_mag` |

The analysis code is frozen with the tag `gaia-dr4-analysis` before 2 December 2026, 12:00 CET; any later change gets an entry here.

## Changes on release day

| # | Date | What | Change | Reason | Effect |
|---|---|---|---|---|---|
| D3 | 2026-12-03 | `tools/gaia_dr4_fetch.py --data-structure` | Run with `DATAMODEL_GAIA` instead of the default `RAW`. The option was in the frozen code; no code changed | The archive refuses `RAW` for DR4: "The 'RAW' data structure has been deprecated - use 'DATAMODEL_GAIA' instead" (HTTP 500) | No effect on method, selection or predictions. See the probe below. Recorded before any hypothesis result was computed |

Probe (`gaia_dr4_fetch.py --probe --data-structure DATAMODEL_GAIA`, 3 December 2026), two named sources, 218 transits, 1,838 CCDs used by AGIS in AL, none dropped as gross:

* The archive returned plain CSV (`EPOCH_ASTROMETRY_DATAMODEL_GAIA_0.csv`, array cells as bracketed lists), not ECSV, although `--format ecsv` was asked. The frozen reader `epochs.read_epoch_astrometry` parses it unchanged.
* Every column the reader needs is present under its registered name.
* The file states no units, so they were checked by value range: `obs_time_tcb` about 2.55e17 (ns since 2010.0 TCB, early 2018), `obs_time_bary_corr` about −3.0e11 (ns, −303 s), `scan_pos_angle` about −130 (degrees), `centroid_pos_al` about 10–11 (mas, consistent with the source's proper motion), `centroid_pos_error_al` 0.12–0.25 (mas), `agis_source_excess_noise` 1.13 (mas). All as the reader assumes.
* No fit or detection was run on the probe sources; both have DR3 orbits and belong to H5.

| # | Date | What | Change | Reason | Effect |
|---|---|---|---|---|---|
| D4 | 2026-12-03 | Selection ADQL (`selection.controls.adql`, `percentile_adql`), applied by `dr4.d4_adql` | `scan_direction_strength_k1`, `_k2` and `duplicated_source` are read from `gaiadr4.all_source_astrometry`, joined on `source_id`, instead of `gaiadr4.gaia_source`. The percentile query also returns `g.source_id`, and the fetch stops if the join repeats a source | The archive rejects the registered queries: "Unknown column g.scan_direction_strength_k1" (and `_k2`); `duplicated_source` is not in DR4's `gaia_source` either. The error is in the record: the draft data model it cites already listed these columns under `all_source_astrometry`; the queries followed DR3, where they were in `gaia_source` | The selection rules of the record (scan-direction strength at or below the bin's 75th percentile, `duplicated_source` false) are applied as written, to the same columns. The registered text cannot run in DR4, so there is no result "under the registered version" to report. A test checks that the corrected queries differ from the registered ones only by the join and the table alias. Found before any selection query had returned rows |
| D5 | 2026-12-03 | `dr4.dr3_companion_query` (written after the record) | `o.nss_solution_type` instead of `o.solution_type` | DR3's `nss_two_body_orbit` names the column `nss_solution_type` (archive schema check) | No effect: the record's rule (Orbital and AstroSpectroSB1 solutions, significance > 20, period < 1500 d) is applied as written |
| D6 | 2026-12-03 | Record items the frozen fetch does not implement | None; listed here so that they are not mistaken for silent omissions | The record's known companions include "planets and brown dwarfs from the NASA Exoplanet Archive with a predicted a0 > 0.1 mas", and `selection.population` asks for aggregate counts of DR4 orbits by period and G bin. The fetch written on 19 November selects neither | No hypothesis uses them: H5 uses the DR3 orbits only, and E1–E4 use controls, DR3 companions and the uploaded sample. They can be added later as exploratory work and will be reported as such |
| D7 | 2026-12-04 | Control queries (`dr4.windowed`, `Fetch._controls`) | Each bin's control query first runs with `AND g.random_index < W` for W = 2×10⁶, 2×10⁷, 2×10⁸, 2×10⁹, then without; the first W that returns the full `TOP n` is kept | The query for G 10–12 failed on the archive twice (HTTP 500), while the same query for G 8–10, a smaller bin, ran: sorting a whole bin by `random_index` is too heavy for the archive | No effect on the selection: `random_index` is a permutation, so every source that passes the cuts outside the window ranks after every one inside it, and a window that returns n rows returns exactly the registered query's n rows. A test fetches with and without windows and gets the same sources. `manifest.json` keeps, per bin, the query that gave the rows, its registered form and every window tried. G 8–10 was fetched before D7, without a window |
| D8 | 2026-12-04 | Auxiliary DR4 tables for the uploaded sample (`dr4.Fetch._query`) | Requested as CSV instead of VOTable. All archive jobs run in the background, and a job that ends in `ERROR` raises with the archive's message | The `nss_two_body_orbit` query finished, but astropy cannot read the VOTable it returns: field `original_solution_types` has arraysize `50x` (E01). Retries then failed with a bare HTTP 500, which astroquery reports without the archive's message | No effect on any value: the same rows and columns in another file format. The auxiliary tables feed E1, E3 and the RUWE and parallax columns; the selection (sample.csv) was complete before this step and is unchanged |
| D9 | 2026-12-21 | Epoch astrometry fetch (`dr4.Fetch.epochs`, `_one_by_one`, `_retry_failed`) | A batch the archive fails on is fetched one source at a time (two tries each) into the same zip, each source's members prefixed with its id. A source that still fails is listed under `failed_sources` in `manifest.json` and left out, and is tried once more at the end of the fetch, into `epoch_astrometry_retry_<id>.zip`; if it comes through it moves to `recovered_sources`. If every source of a batch fails, the archive itself is failing and the run stops as before. The same commit brings main's reset-safe writing (files and manifest under their final names only when complete) onto the fetch | The fetch stopped for good at sources 23101–23105 (batch 4620 of 20007, batches of 5 as the archive's helpdesk advised): fetched alone, three of them came through and two did not (HTTP 500 "getOutputStream() has already been called", and a closed connection), so the batch failed on every run | No effect on any value that is fetched. A source the archive never serves has no epoch astrometry in the analysis; sources still missing when the fetch ends are listed in the results with their sample (control, DR3 companion, named), so that any imbalance is visible. Made after 4,620 batches had been fetched with the earlier code; none of them is fetched again |

D4, D5, D7, D8 and D9 change `scidatasim/experiments/astrometry/dr4.py` and its test only. They are made on top of the frozen tag `gaia-dr4-analysis`: D4 and D5 tagged `gaia-dr4-analysis-d4`, D7 on top of it tagged `gaia-dr4-analysis-d7`, D8 on top of that tagged `gaia-dr4-analysis-d8`, D9 on top of that tagged `gaia-dr4-analysis-d9`. The fetch and analysis are run from `gaia-dr4-analysis-d9` (before 21 December, from `gaia-dr4-analysis-d8`). The same commits are on main.

Note on the percentile sample (not a deviation). In DR4, `random_index` is a permutation over all of `gaia_source`, so the registered `random_index < 2000000` keeps about 0.1 % of each G bin, not "2,000,000 per bin" as the record's prose says. The ADQL is what was registered and is run as written; `manifest.json` records the number of sources behind each bin's percentiles (`thresholds.<bin>.n`).

## To check on release day (2 December 2026)

| Item | Registered assumption | Outcome |
|---|---|---|
| DataLink `data_structure` and format | `RAW`, `ecsv`; read by `epochs.read_epoch_astrometry` | `DATAMODEL_GAIA` (D3); plain CSV delivered, read unchanged |
| Table and column names | Draft data model, issue D | Epoch astrometry: no renaming; units as assumed, checked by value range (D3). Catalogue: three columns in another table (D4), one DR3 column name (D5) |
| Percentile thresholds per G bin | Resolved by the registered ADQL | (fill in: values from `manifest.json`) |
