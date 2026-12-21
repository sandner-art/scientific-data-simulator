"""Gaia DR4 after the release: the selection, the fetch and the analysis pre-registered in
10.5281/zenodo.24370371 (record made with scidatasim 0.7.0, commit b30a7e9).

Everything here calls the registered method (:func:`.fit.detect`, :func:`.fit.orbit_noncentrality`,
:func:`.fit.excess_noise`, :func:`.epochs.source_epochs`) unchanged. What the record leaves open is
fixed here and reported as such by the analysis (``CHOICES``): seeds for the null replicates and
the injected orbits, how DR3 orbits are carried to DR4, how known companions are matched.

Network access goes through a ``client`` with astroquery's ``Gaia`` interface
(``launch_job_async``, ``load_data``), so the fetch can be tested without the archive.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np
import pandas as pd

from .model import DAYS_PER_YEAR, Orbit

DR4, DR3 = "gaiadr4", "gaiadr3"
#: DR3 orbits give ``t_periastron`` in days from J2016.0; DR4 counts from J2017.5.
DR3_TO_DR4_DAYS = -1.5 * DAYS_PER_YEAR
KNOWN_BLACK_HOLES = {"Gaia BH1": 4373465352415301632, "Gaia BH2": 5870569352746779008,
                     "Gaia BH3": 4318465066420528000}  # Gaia DR3 source_id
#: Seeds and rules the record does not fix (reported with the results).
CHOICES = {
    "h1_seed": "numpy default_rng(400000 + control index); replicates drawn in order",
    "injection": "AstrometricBinaryExperiment({'seed': 300000 + control index, 'companion': True}) - its orbit "
                 "(defaults: period 20-2000 d log-uniform, a0 0.06-2 mas log-uniform, e < 0.7, isotropic)",
    "dr3_orbit": "DR3 Thiele-Innes A, B, F, G (mas), period, eccentricity; t_periastron shifted from J2016.0 to "
                 "J2017.5 (minus 547.875 d)",
    "dr3_match": "gaiadr4.dr3_neighbourhood: for each DR3 source the DR4 source with the smallest angular_distance, "
                 "|magnitude_difference| < 0.5",
    "h5_final_period": "fit.detect's period_best (the Keplerian period when detected, else the periodogram peak)",
    "d4_table": "deviation D4: scan_direction_strength_k1, _k2 and duplicated_source are read from "
                "gaiadr4.all_source_astrometry (joined on source_id), where DR4 has them; the registered ADQL "
                "named gaiadr4.gaia_source, which has no such columns. Selection rules unchanged",
    "d5_dr3_column": "deviation D5: DR3 nss_two_body_orbit's solution type is the column nss_solution_type",
    "d8_auxiliary_csv": "deviation D8: the auxiliary DR4 tables are requested as CSV (astropy cannot parse "
                        "the VOTable field original_solution_types, arraysize '50x'); a failed archive job "
                        "reports the archive's error message",
    "d7_window": "deviation D7: each control query first runs with 'AND g.random_index < W' for W = 2e6, 2e7, "
                 "2e8, 2e9, then without; the first W that returns the full TOP n is kept. That gives exactly "
                 "the registered query's rows (see dr4.windowed)",
}

#: Deviation D7: random_index windows tried for each control query, smallest first (None: no window).
CONTROL_WINDOWS = (2_000_000, 20_000_000, 200_000_000, 2_000_000_000, None)

#: Deviation D4: the columns the registered ADQL took from ``gaia_source`` that DR4 keeps in
#: ``all_source_astrometry`` (as the draft data model the record cites already had them).
D4_COLUMNS = ("scan_direction_strength_k1", "scan_direction_strength_k2", "duplicated_source")
D4_JOIN = f"JOIN {DR4}.all_source_astrometry AS a ON a.source_id = g.source_id"


# ---------------------------------------------------------------------------- the record
def load_record(path: str) -> Dict[str, Any]:
    """The pre-registration record, its own hash checked (``record_sha256``)."""
    with open(path, encoding="utf-8") as f:
        record = json.load(f)
    body = {k: v for k, v in record.items() if k != "record_sha256"}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True, separators=(",", ":"), ensure_ascii=False,
                                       default=float).encode("utf-8")).hexdigest()
    if digest != record.get("record_sha256"):
        raise ValueError(f"{path}: record_sha256 does not match its content")
    return record


def hypothesis(record: Dict[str, Any], hid: str) -> Dict[str, Any]:
    for h in record["hypotheses"]:
        if h["id"] == hid:
            return h
    raise KeyError(hid)


# ---------------------------------------------------------------------------- queries
def d4_adql(adql: str) -> str:
    """Deviation D4 applied to a registered selection query: the three columns come from
    ``all_source_astrometry`` (alias ``a``, joined on ``source_id``) instead of ``gaia_source``.
    Nothing else in the query changes; a query without them is returned unchanged."""
    if not any(f"g.{c}" in adql for c in D4_COLUMNS):
        return adql
    flags = f"JOIN {DR4}.all_source_flags AS f ON f.source_id = g.source_id"
    if flags not in adql:
        raise ValueError("D4: the registered query no longer has the all_source_flags join")
    for c in D4_COLUMNS:
        adql = adql.replace(f"g.{c}", f"a.{c}")
    return adql.replace(flags, flags + "\n" + D4_JOIN, 1)


def percentile_query(record, g_lo: float, g_hi: float) -> str:
    """The registered percentile query with D4, and ``g.source_id`` added so that the fetch can check
    that the join gives one row per source."""
    q = d4_adql(record["selection"]["controls"]["percentile_adql"].format(g_lo=g_lo, g_hi=g_hi))
    return q.replace("SELECT ", "SELECT g.source_id, ", 1)


def resolve_percentiles(table: pd.DataFrame) -> Dict[str, float]:
    """The bin's thresholds: 25th percentile of matched transits, 75th of scan-direction strengths."""
    t = table.rename(columns=str.lower)
    if "source_id" in t and t["source_id"].duplicated().any():
        raise ValueError("percentile query: a source appears twice (all_source_astrometry join, D4)")
    return {"matched_transits_p25": float(np.nanpercentile(t["astrometric_matched_transits"], 25)),
            "k1_p75": float(np.nanpercentile(t["scan_direction_strength_k1"], 75)),
            "k2_p75": float(np.nanpercentile(t["scan_direction_strength_k2"], 75)), "n": int(len(t))}


def control_query(record, g_lo: float, g_hi: float, percentiles: Dict[str, float], n: Optional[int] = None) -> str:
    size = n if n is not None else int(record["selection"]["controls"]["size"].split()[0])
    return d4_adql(record["selection"]["controls"]["adql"]).format(
        n=size, g_lo=g_lo, g_hi=g_hi, matched_transits_p25=int(np.floor(percentiles["matched_transits_p25"])),
        k1_p75=repr(percentiles["k1_p75"]), k2_p75=repr(percentiles["k2_p75"]))


def windowed(query: str, below: Optional[int]) -> str:
    """Deviation D7: the control query restricted to ``g.random_index < below``.

    The registered query returns the first n sources by ``random_index`` (a permutation, so no
    ties) among those that pass its cuts. Every passing source outside the window has a larger
    ``random_index`` than every one inside it. So when the windowed query returns n rows, they are
    exactly the registered query's n rows; when it returns fewer, a wider window is needed. The
    window only lets the archive stop early instead of sorting a whole G bin."""
    if below is None:
        return query
    order = "\nORDER BY g.random_index"
    if query.count(order) != 1:
        raise ValueError("D7: the control query no longer ends with ORDER BY g.random_index")
    return query.replace(order, f"\n  AND g.random_index < {int(below)}{order}")


def dr3_companion_query() -> str:
    """DR3 astrometric orbits with significance > 20 and period < 1500 d that have DR4 epoch
    astrometry, with their DR4 neighbours (all candidates; :func:`best_match` picks one)."""
    return f"""SELECT o.source_id AS dr3_source_id, o.nss_solution_type AS solution_type, o.period, o.period_error, o.eccentricity,
       o.t_periastron, o.a_thiele_innes, o.b_thiele_innes, o.f_thiele_innes, o.g_thiele_innes,
       o.significance, n.source_id AS source_id, n.angular_distance, n.magnitude_difference
FROM {DR3}.nss_two_body_orbit AS o
JOIN {DR4}.dr3_neighbourhood AS n ON n.dr3_source_id = o.source_id
JOIN {DR4}.all_source_flags AS f ON f.source_id = n.source_id
WHERE o.nss_solution_type IN ('Orbital', 'AstroSpectroSB1') AND o.significance > 20 AND o.period < 1500
  AND f.has_epoch_astrometry = 'true'"""


def named_query(dr3_ids: Sequence[int]) -> str:
    ids = ", ".join(str(int(i)) for i in dr3_ids)
    return f"""SELECT n.dr3_source_id, n.source_id, n.angular_distance, n.magnitude_difference
FROM {DR4}.dr3_neighbourhood AS n WHERE n.dr3_source_id IN ({ids})"""


def auxiliary_queries() -> Dict[str, str]:
    """DR4 rows for the uploaded sample (``TAP_UPLOAD.sample`` with a ``source_id`` column)."""
    return {
        "nss_two_body_orbit": f"SELECT o.* FROM TAP_UPLOAD.sample AS s JOIN {DR4}.nss_two_body_orbit AS o "
                              "ON o.source_id = s.source_id",
        "spurious_signal": f"SELECT p.* FROM TAP_UPLOAD.sample AS s JOIN {DR4}.spurious_signal AS p "
                           "ON p.source_id = s.source_id",
        "gaia_source": f"SELECT g.source_id, g.phot_g_mean_mag, g.ruwe, g.parallax, g.parallax_error, "
                       f"g.astrometric_excess_noise FROM TAP_UPLOAD.sample AS s JOIN {DR4}.gaia_source AS g "
                       "ON g.source_id = s.source_id",
    }


def best_match(table: pd.DataFrame, max_dmag: float = 0.5) -> pd.DataFrame:
    """One DR4 source per DR3 source: the nearest neighbour with |dG| < ``max_dmag``."""
    t = table.rename(columns=str.lower)
    t = t[np.abs(t["magnitude_difference"].fillna(0.0)) < max_dmag]
    return t.sort_values(["dr3_source_id", "angular_distance"]).groupby("dr3_source_id", as_index=False).first()


def dr3_orbit(row) -> Orbit:
    """A DR3 ``nss_two_body_orbit`` row as an :class:`Orbit` on the DR4 time axis."""
    v = {k: float(row[k]) for k in ("period", "eccentricity", "t_periastron", "a_thiele_innes", "b_thiele_innes",
                                    "f_thiele_innes", "g_thiele_innes")}
    return Orbit(v["period"], v["eccentricity"], v["t_periastron"] + DR3_TO_DR4_DAYS,
                 v["a_thiele_innes"], v["b_thiele_innes"], v["f_thiele_innes"], v["g_thiele_innes"])


# ---------------------------------------------------------------------------- fetch
def _finish(job):
    """Wait for an archive job started in the background; on ``ERROR`` raise with the archive's
    own message, which astroquery otherwise hides behind a bare HTTP 500 (D8)."""
    if hasattr(job, "wait_for_job_end"):
        _, phase = job.wait_for_job_end()
        if phase == "ERROR":
            raise RuntimeError(f"archive job {getattr(job, 'jobid', '?')} ended in ERROR: {job.get_error()}")
    return job


def _table(job_or_table) -> pd.DataFrame:
    job_or_table = _finish(job_or_table)
    table = job_or_table.get_results() if hasattr(job_or_table, "get_results") else job_or_table
    if hasattr(table, "to_pandas"):
        table = table.to_pandas()
    return pd.DataFrame(table).rename(columns=str.lower)


def sha256_path(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


class Fetch:
    """The registered selection and fetch, step by step, into ``out``; every query, row count and file
    (with SHA-256) goes into ``manifest.json``. Steps already done (their file exists) are skipped,
    so an interrupted fetch resumes."""

    def __init__(self, client, record: Dict[str, Any], out: str, batch: int = 1000, data_release: str = "Gaia DR4",
                 data_structure: str = "RAW", fmt: str = "ecsv", per_bin: Optional[int] = None, log=print):
        self.client, self.record, self.out, self.batch = client, record, out, int(batch)
        self.data_release, self.data_structure, self.fmt, self.per_bin, self.log = \
            data_release, data_structure, fmt, per_bin, log
        os.makedirs(out, exist_ok=True)
        self.manifest_path = os.path.join(out, "manifest.json")
        self.manifest = {"record_sha256": record.get("record_sha256"), "steps": {}, "files": {}}
        if os.path.exists(self.manifest_path):
            with open(self.manifest_path, encoding="utf-8") as f:
                self.manifest = json.load(f)

    def _save(self):
        tmp = self.manifest_path + ".part"
        with open(tmp, "w", encoding="utf-8") as f:
            json.dump(self.manifest, f, indent=1)
        os.replace(tmp, self.manifest_path)

    def _query(self, name: str, query: str, upload: Optional[str] = None) -> pd.DataFrame:
        path = os.path.join(self.out, f"{name}.csv")
        if os.path.exists(path):
            return pd.read_csv(path)
        self.log(f"query {name}")
        kwargs = {"background": True}
        if upload:  # D8: auxiliary tables as CSV; astropy cannot read some DR4 VOTable fields
            kwargs.update(upload_resource=upload, upload_table_name="sample", output_format="csv")
        table = _table(self.client.launch_job_async(query, **kwargs))
        _to_csv(table, path)
        self.manifest["steps"][name] = {"query": query, "rows": int(len(table)),
                                        "retrieved_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.manifest["files"][f"{name}.csv"] = sha256_path(path)
        self._save()
        return table

    def select(self) -> pd.DataFrame:
        """Percentiles and controls per G bin, then DR3 companions and the named black holes."""
        frames = []
        for g_lo, g_hi in self.record["selection"]["controls"]["g_bins"]:
            tag = f"{g_lo:g}-{g_hi:g}"
            pct = resolve_percentiles(self._query(f"percentiles_G{tag}", percentile_query(self.record, g_lo, g_hi)))
            self.manifest["steps"].setdefault("thresholds", {})[tag] = pct
            controls = self._controls(f"controls_G{tag}", control_query(self.record, g_lo, g_hi, pct, self.per_bin))
            if controls["source_id"].duplicated().any():
                raise ValueError(f"controls_G{tag}: a source appears twice (all_source_astrometry join, D4)")
            frames.append(controls.assign(sample="control", g_bin=tag))
        comp = best_match(self._query("dr3_companions", dr3_companion_query()))
        named = best_match(self._query("named", named_query(list(KNOWN_BLACK_HOLES.values()))))
        names = {v: k for k, v in KNOWN_BLACK_HOLES.items()}
        named = named.assign(name=[names.get(int(i), "") for i in named["dr3_source_id"]])
        sample = pd.concat(frames + [comp.assign(sample="dr3_companion"), named.assign(sample="named")],
                           ignore_index=True)
        _to_csv(sample, os.path.join(self.out, "sample.csv"))
        self.manifest["files"]["sample.csv"] = sha256_path(os.path.join(self.out, "sample.csv"))
        self._save()
        return sample

    def _controls(self, name: str, query: str) -> pd.DataFrame:
        """One G bin's controls through the D7 windows; the file and manifest step keep the query
        that gave the rows, the registered form and every window tried. A bin fetched before D7
        (one unwindowed query, as for G 8-10) is kept as it is: it has the same rows."""
        path = os.path.join(self.out, f"{name}.csv")
        if os.path.exists(path):
            return pd.read_csv(path)
        n = int(re.search(r"SELECT TOP (\d+) ", query).group(1))
        tried = []
        for below in CONTROL_WINDOWS:
            q = windowed(query, below)
            self.log(f"query {name}" + (f" (random_index < {below:,})" if below else " (no window)"))
            table = _table(self.client.launch_job_async(q, background=True))
            tried.append({"random_index_below": below, "rows": int(len(table))})
            if len(table) >= n:
                break
        _to_csv(table, path)
        self.manifest["steps"][name] = {"query": q, "registered_form": query, "rows": int(len(table)),
                                        "windows_tried": tried,
                                        "retrieved_utc": pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")}
        self.manifest["files"][f"{name}.csv"] = sha256_path(path)
        self._save()
        return table

    def auxiliary(self, sample: pd.DataFrame) -> None:
        ids = pd.DataFrame({"source_id": sorted(set(int(i) for i in sample["source_id"]))})
        upload = os.path.join(self.out, "sample_ids.csv")
        ids.to_csv(upload, index=False)
        try:  # astroquery uploads VOTable; write one if astropy is there, else the CSV path
            from astropy.table import Table
            upload = os.path.join(self.out, "sample_ids.vot")
            Table.from_pandas(ids).write(upload, format="votable", overwrite=True)
        except ImportError:
            pass
        for name, query in auxiliary_queries().items():
            self._query(f"dr4_{name}", query, upload=upload)

    def epochs(self, sample: pd.DataFrame) -> List[str]:
        ids = sorted(set(int(i) for i in sample["source_id"]))
        files = []
        for k in range(0, len(ids), self.batch):
            name = f"epoch_astrometry_{k // self.batch:03d}.zip"
            path = os.path.join(self.out, name)
            files.append(path)
            if self._have_batch(name, path):
                continue
            self.log(f"epoch astrometry {k + 1}-{min(k + self.batch, len(ids))} of {len(ids)}")
            batch = ids[k:k + self.batch]
            try:
                self._load(batch, path)
            except Exception as e:  # noqa: BLE001 - D9: one source the archive cannot serve stops a batch
                if len(batch) == 1:
                    raise
                self.log(f"{name}: failed ({type(e).__name__}: {str(e)[:120]}); fetching its sources one at a time")
                self._one_by_one(batch, name, path, e)
            self.manifest["files"][name] = sha256_path(path)
            self._save()
        files += self._retry_failed()
        return files

    def _load(self, ids: List[int], path: str) -> None:
        """One DataLink call for ``ids``; ``path`` gets its final name only when complete."""
        tmp = path + ".part"
        if os.path.exists(tmp):
            os.remove(tmp)
        result = self.client.load_data(ids=ids, data_release=self.data_release, retrieval_type="EPOCH_ASTROMETRY",
                                       data_structure=self.data_structure, format=self.fmt, output_file=tmp)
        if os.path.exists(tmp):
            os.replace(tmp, path)
        else:  # newer astroquery ignores output_file and returns the tables
            _write_tables(result, path)

    def _one_by_one(self, batch: List[int], name: str, path: str, error: Exception, tries: int = 2) -> None:
        """D9: a batch the archive fails on is fetched source by source into one zip (each source's
        members prefixed with its id). A source that fails ``tries`` times is listed under
        ``failed_sources`` in the manifest and left out; it is tried again at the end of the fetch.
        If every source fails, the archive itself is failing: the original error is raised and the
        batch is tried again on the next run."""
        import zipfile
        singles, failed = {}, {}
        for sid in batch:
            single = f"{path}.{sid}.part"  # never ends in .zip: the analysis cannot pick it up
            for attempt in range(tries):
                try:
                    self._load([sid], single)
                    singles[sid] = single
                    break
                except Exception as e:  # noqa: BLE001 - recorded with the source
                    failed[sid] = f"{type(e).__name__}: {str(e)[:300]}"
            if sid in singles:
                failed.pop(sid, None)
        if not singles:
            raise error
        with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_DEFLATED) as out:
            for sid, single in singles.items():
                with zipfile.ZipFile(single) as zf:
                    for member in zf.namelist():
                        if not member.endswith("/"):
                            out.writestr(f"{sid}-{os.path.basename(member)}", zf.read(member))
        os.replace(path + ".part", path)
        for single in singles.values():
            os.remove(single)
        now = pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ")
        self.manifest.setdefault("split_batches", {})[name] = {"error": f"{type(error).__name__}: {str(error)[:300]}",
                                                               "fetched": sorted(singles), "failed": sorted(failed),
                                                               "utc": now}
        for sid, why in failed.items():
            self.manifest.setdefault("failed_sources", {})[str(sid)] = {"batch": name, "error": why, "utc": now}
            self.log(f"source {sid} left out of {name}: {why[:120]}")

    def _retry_failed(self) -> List[str]:
        """D9: each source left out of a batch is tried once more, into its own zip; one that comes
        through moves from ``failed_sources`` to ``recovered_sources``."""
        files = []
        for sid, entry in sorted((self.manifest.get("failed_sources") or {}).items()):
            name = f"epoch_astrometry_retry_{sid}.zip"
            path = os.path.join(self.out, name)
            if not self._have_batch(name, path):
                try:
                    self._load([int(sid)], path)
                except Exception as e:  # noqa: BLE001 - it stays listed, with the latest error
                    entry.update(error=f"{type(e).__name__}: {str(e)[:300]}",
                                 utc=pd.Timestamp.now("UTC").strftime("%Y-%m-%dT%H:%M:%SZ"))
                    self._save()
                    continue
                self.manifest["files"][name] = sha256_path(path)
            self.manifest.setdefault("recovered_sources", {})[sid] = self.manifest["failed_sources"].pop(sid)
            self._save()
            files.append(path)
        return files

    def _have_batch(self, name: str, path: str) -> bool:
        """A batch counts as fetched only if its file opens as a zip and the manifest has its hash;
        anything else (a file cut by a crash or reset, or one the manifest never recorded) is
        removed and fetched again."""
        if not os.path.exists(path):
            return False
        if name in self.manifest["files"]:
            import zipfile
            try:
                with zipfile.ZipFile(path):
                    pass
                if os.path.exists(path + ".part"):  # left by an attempt that a later run completed
                    os.remove(path + ".part")
                return True
            except (zipfile.BadZipFile, OSError):
                pass
        self.log(f"{name}: incomplete or unrecorded, fetching it again")
        os.remove(path)
        self.manifest["files"].pop(name, None)
        return False

    def run(self) -> Dict[str, Any]:
        sample = self.select()
        self.auxiliary(sample)
        self.epochs(sample)
        return self.manifest


def _to_csv(frame: pd.DataFrame, path: str) -> None:
    """Write a CSV under its final name only once it is complete."""
    frame.to_csv(path + ".part", index=False)
    os.replace(path + ".part", path)


def _write_tables(result, path: str) -> None:
    import zipfile
    with zipfile.ZipFile(path + ".part", "w", zipfile.ZIP_DEFLATED) as zf:
        for name, tables in (result or {}).items():
            for i, table in enumerate(tables if isinstance(tables, list) else [tables]):
                if hasattr(table, "colnames"):  # astropy: to_pandas() refuses multidimensional columns
                    frame = pd.DataFrame({c: list(np.asarray(table[c])) if np.ndim(table[c]) > 1
                                          else np.asarray(table[c]) for c in table.colnames})
                else:
                    frame = pd.DataFrame(table)
                for col in frame.columns:  # arrays as JSON lists, readable by epochs.read_epoch_astrometry
                    if len(frame) and isinstance(frame[col].iloc[0], (list, np.ndarray)):
                        frame[col] = [json.dumps(np.asarray(v).tolist()) for v in frame[col]]
                zf.writestr(f"{os.path.splitext(os.path.basename(name))[0]}_{i}.csv", frame.to_csv(index=False))
    os.replace(path + ".part", path)


def iter_sources(frame: pd.DataFrame) -> Iterable:
    """(source_id, rows) per source, grouped once (``epochs.source_epochs`` filters a frame)."""
    for sid, rows in frame.groupby("source_id", sort=True):
        yield int(sid), rows
