# scidatasim/adql.py
"""Check ADQL queries against a column catalog before they are frozen.

A pre-registered selection is only as good as its queries. The Gaia DR4 test (deviations D4 and
D5 in ``docs/preregistration/deviations_gaia_dr4.md``) registered queries that took three columns
from the wrong table and named one DR3 column wrongly; the archive found it on release day. Both
errors were visible in the draft data model months earlier. This module finds them before the freeze:

    catalog = load_catalog("dr4_columns.csv")      # table_name, column_name (a TAP_SCHEMA export)
    for found in check_record(record, catalog):    # every ADQL string in the record
        print(found["path"], found["problems"])

The parser is deliberately small. It reads ``FROM`` and ``JOIN`` clauses with their aliases and
every ``alias.column`` reference outside string literals; it does not resolve unqualified columns,
sub-queries or comma-separated ``FROM`` lists, and it ignores ``TAP_UPLOAD`` tables (they exist
only in the request). What it reports is a list of concrete problems, each with the tables of the
catalog that do have the missing column, and close spellings in the table that was named.

A catalog for a TAP service is one query away, e.g. for Gaia DR4::

    SELECT table_name, column_name FROM tap_schema.columns WHERE table_name LIKE 'gaiadr4.%'
"""
from __future__ import annotations

import csv
import difflib
import json
import re
from typing import Any, Dict, Iterable, Iterator, List, Mapping, Set, Tuple

Catalog = Dict[str, Set[str]]

_KEYWORDS = {"on", "where", "join", "inner", "left", "right", "outer", "full", "cross", "natural",
             "group", "order", "having", "union", "using", "as", "and", "or", "limit", "offset"}
_TABLE = re.compile(r"\b(?:FROM|JOIN)\s+([A-Za-z_]\w*(?:\.[A-Za-z_]\w*)?)(?:\s+(?:AS\s+)?([A-Za-z_]\w*))?",
                    re.IGNORECASE)
_REF = re.compile(r"(?<![\w.])([A-Za-z_]\w*)\.(\*|[A-Za-z_]\w*)(?![\w.])")
_STRING = re.compile(r"'(?:[^']|'')*'")


def load_catalog(path: str) -> Catalog:
    """A column catalog from a CSV with ``table_name`` and ``column_name`` columns (a TAP_SCHEMA
    export; other columns are ignored) or from JSON ``{table: [column, ...]}``. Names are lowercased."""
    if path.lower().endswith(".json"):
        with open(path, encoding="utf-8") as f:
            raw = json.load(f)
        return {str(t).lower(): {str(c).lower() for c in cols} for t, cols in raw.items()}
    catalog: Catalog = {}
    with open(path, newline="", encoding="utf-8") as f:
        for row in csv.DictReader(f):
            row = {k.strip().lower(): (v or "").strip() for k, v in row.items() if k}
            catalog.setdefault(row["table_name"].lower(), set()).add(row["column_name"].lower())
    return catalog


def tables(query: str) -> Dict[str, str]:
    """``{alias: table}`` from the ``FROM`` and ``JOIN`` clauses (a table without an alias is its
    own alias, by its last name part)."""
    text = _STRING.sub("''", query)
    found = {}
    for table, alias in _TABLE.findall(text):
        if alias and alias.lower() in _KEYWORDS:
            alias = ""
        found[(alias or table.split(".")[-1]).lower()] = table.lower()
    return found


def references(query: str) -> List[Tuple[str, str]]:
    """Every ``alias.column`` outside string literals and outside ``FROM``/``JOIN`` table names."""
    text = _STRING.sub("''", query)
    named = {t for t in tables(query).values()}
    refs = []
    for m in _REF.finditer(text):
        if f"{m.group(1)}.{m.group(2)}".lower() in named:
            continue
        refs.append((m.group(1).lower(), m.group(2).lower()))
    return refs


def check_query(query: str, catalog: Mapping[str, Set[str]]) -> List[Dict[str, Any]]:
    """Problems in one query: tables the catalog lacks, aliases that name no table, and columns
    their table lacks (with ``found_in``: catalog tables that have the column, and ``close``:
    similar names in the named table). Tables of schemas the catalog does not cover are skipped."""
    aliases = tables(query)
    schemas = {t.split(".")[0] for t in catalog if "." in t}
    problems: List[Dict[str, Any]] = []
    for alias, table in sorted(aliases.items()):
        schema = table.split(".")[0] if "." in table else ""
        if schema == "tap_upload" or (schema and schema not in schemas):
            continue
        if table not in catalog:
            problems.append({"kind": "table", "table": table,
                             "close": difflib.get_close_matches(table, list(catalog), n=3)})
    seen = set()
    for alias, column in references(query):
        if (alias, column) in seen or column == "*":
            continue
        seen.add((alias, column))
        if alias not in aliases:
            if alias not in schemas and alias != "tap_upload":
                problems.append({"kind": "alias", "ref": f"{alias}.{column}"})
            continue
        table = aliases[alias]
        if table not in catalog or column in catalog[table]:
            continue
        problems.append({"kind": "column", "ref": f"{alias}.{column}", "table": table, "column": column,
                         "found_in": sorted(t for t, cols in catalog.items() if column in cols),
                         "close": difflib.get_close_matches(column, sorted(catalog[table]), n=3, cutoff=0.6)})
    return problems


def queries_in(obj: Any, path: str = "") -> Iterator[Tuple[str, str]]:
    """``(json_path, text)`` for every string in a record that looks like a query (SELECT ... FROM)."""
    if isinstance(obj, dict):
        for k, v in obj.items():
            yield from queries_in(v, f"{path}/{k}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            yield from queries_in(v, f"{path}[{i}]")
    elif isinstance(obj, str) and re.search(r"\bSELECT\b", obj, re.I) and re.search(r"\bFROM\b", obj, re.I):
        yield path or "/", obj


def check_record(record: Any, catalog: Mapping[str, Set[str]],
                 extra: Iterable[Tuple[str, str]] = ()) -> List[Dict[str, Any]]:
    """Every query in ``record`` (and ``extra`` ``(name, text)`` pairs, e.g. queries that live in
    code), each with its problems; queries without problems are listed with an empty list."""
    out = []
    for path, text in list(queries_in(record)) + list(extra):
        out.append({"path": path, "tables": tables(text), "problems": check_query(text, catalog)})
    return out


def describe(problem: Dict[str, Any]) -> str:
    if problem["kind"] == "table":
        hint = f" (close: {', '.join(problem['close'])})" if problem["close"] else ""
        return f"table {problem['table']} is not in the catalog{hint}"
    if problem["kind"] == "alias":
        return f"{problem['ref']}: no table has this alias"
    where = f"; it is in {', '.join(problem['found_in'])}" if problem["found_in"] else ""
    close = f"; close names in {problem['table']}: {', '.join(problem['close'])}" if problem["close"] else ""
    return f"{problem['ref']}: {problem['table']} has no column {problem['column']}{where}{close}"


def markdown(results: List[Dict[str, Any]]) -> str:
    bad = [r for r in results if r["problems"]]
    lines = [f"# Query check\n\n{len(results)} queries, {len(bad)} with problems.\n"]
    for r in results:
        lines.append(f"* `{r['path']}`: " + ("ok" if not r["problems"] else ""))
        lines += [f"  * {describe(p)}" for p in r["problems"]]
    return "\n".join(lines) + "\n"
