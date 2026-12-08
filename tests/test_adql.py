"""``scidatasim.adql``: the query check that would have caught Gaia DR4 deviations D4 and D5."""
import json
import os

from scidatasim import adql
from scidatasim.cli import main
from scidatasim.experiments.astrometry import dr4

HERE = os.path.dirname(__file__)
RECORD = os.path.join(HERE, "..", "docs", "preregistration", "preregistration_gaia_dr4.json")
COLUMNS = os.path.join(HERE, "data", "gaia_dr4_columns.csv")

#: the DR3 companion query as written before D5
OLD_COMPANIONS = dr4.dr3_companion_query().replace("o.nss_solution_type AS solution_type", "o.solution_type") \
    .replace("o.nss_solution_type IN", "o.solution_type IN")


def test_parser_reads_tables_aliases_and_references():
    q = ("SELECT g.ra, o.*, x.y FROM gaiadr4.gaia_source AS g JOIN tap_upload.sample s ON s.source_id = g.source_id "
         "WHERE g.flag = 'a.b' AND g.dec > 0")
    assert adql.tables(q) == {"g": "gaiadr4.gaia_source", "s": "tap_upload.sample"}
    refs = adql.references(q)
    assert ("g", "ra") in refs and ("o", "*") in refs and ("s", "source_id") in refs
    assert ("a", "b") not in refs  # inside a string literal
    assert ("gaiadr4", "gaia_source") not in refs  # a table name, not a column


def test_registered_queries_show_d4_with_the_right_table():
    catalog = adql.load_catalog(COLUMNS)
    record = json.load(open(RECORD, encoding="utf-8"))
    results = adql.check_record(record, catalog)
    paths = {r["path"]: r for r in results}
    controls = paths["/selection/controls/adql"]["problems"]
    missing = {p["column"]: p for p in controls if p["kind"] == "column"}
    assert set(missing) == {"scan_direction_strength_k1", "scan_direction_strength_k2", "duplicated_source"}
    assert all(p["found_in"] == ["gaiadr4.all_source_astrometry"] for p in missing.values())
    assert {p["column"] for p in paths["/selection/controls/percentile_adql"]["problems"]} == \
        {"scan_direction_strength_k1", "scan_direction_strength_k2"}


def test_corrected_queries_pass_and_d5_is_found():
    catalog = adql.load_catalog(COLUMNS)
    record = json.load(open(RECORD, encoding="utf-8"))
    fixed = [("controls", dr4.d4_adql(record["selection"]["controls"]["adql"])),
             ("percentiles", dr4.percentile_query(record, 8, 10)),
             ("companions", dr4.dr3_companion_query()),
             ("named", dr4.named_query([1, 2]))] + list(dr4.auxiliary_queries().items())
    assert all(not r["problems"] for r in adql.check_record({}, catalog, fixed))
    old = adql.check_query(OLD_COMPANIONS, catalog)
    assert [p["ref"] for p in old] == ["o.solution_type"]
    assert old[0]["close"][0] == "nss_solution_type" and old[0]["found_in"] == []


def test_unknown_table_and_alias_and_other_schemas():
    catalog = {"gaiadr4.gaia_source": {"ra"}}
    p = adql.check_query("SELECT g.ra, h.x FROM gaiadr4.gaia_sourc AS g", catalog)
    assert {x["kind"] for x in p} == {"table", "alias"}
    assert adql.check_query("SELECT t.anything FROM other.table AS t", catalog) == []  # schema not covered
    assert "gaia_source" in adql.describe(p[0])


def test_cli(tmp_path, capsys):
    q = tmp_path / "old.sql"
    q.write_text(OLD_COMPANIONS, encoding="utf-8")
    assert main(["check-queries", RECORD, "--columns", COLUMNS, "--query", f"companions={q}"]) == 1
    out = capsys.readouterr().out
    assert "all_source_astrometry" in out and "nss_solution_type" in out and "companions" in out
    js = tmp_path / "c.json"
    js.write_text(json.dumps({"gaiadr3.nss_two_body_orbit": sorted(adql.load_catalog(COLUMNS)["gaiadr3.nss_two_body_orbit"]),
                              "gaiadr4.dr3_neighbourhood": ["dr3_source_id", "source_id", "angular_distance",
                                                            "magnitude_difference"],
                              "gaiadr4.all_source_flags": ["source_id", "has_epoch_astrometry"]}), encoding="utf-8")
    good = tmp_path / "new.sql"
    good.write_text(dr4.dr3_companion_query(), encoding="utf-8")
    assert main(["check-queries", "--columns", str(js), "--query", str(good), "--json"]) == 0
