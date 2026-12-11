"""AlphaGenome 2 (the API) on the variant benchmarks, in the form ``variant_bench.py``'s reports read, so the board
ranks it beside our models and AlphaGenome 1. Evaluation only: AlphaGenome's outputs are non-commercial and its
terms forbid training on them; nothing written here feeds a training job.

    uv run python scripts/kron_dna/variant_bench_ag2.py OUT --sites-from PRED --like PRED_AG1 [--head chiptf]
        [--cells REGEX] [--condition CURIE] [--label L] [--model all-folds] [--workers 4] [--limit N] [--ag-dir D]
        [--calls DIR] [--keep 2048] [--per-minute N]

AlphaGenome 2 predicts one condition (cell type, tissue) per call, so a site is called once per condition, the
condition's ontology term taken from AlphaGenome 1's track dump by the biosample's name:

    chiptf      once per biosample among the site's rows' channels (allele-specific binding); its CHIP_TF tracks
                fill our channels of that biosample by factor (observed tracks first; an imputed one only where no
                observed one exists, counted in the record)
    dnase196b   once per biosample of our channels that ``--cells`` matches (a regex on the biosample; HAR reads its
                neural ones); its DNASE tracks (their mean) fill every channel of that biosample
    splice      once, in the cell the assay was run in (``--condition``: HEK293 for MFASS, HepG2 for Vex-seq); its
                SPLICE_SITES fill donor / acceptor per strand, as logits, the highest over the flank

``--sites-from`` is a prediction on the benchmark (ours or AlphaGenome 1's: its ``sites.parquet`` and its scoring
settings: window, flank, read column, the table), so AlphaGenome 2 reads the same sites in the same 131 kb window.
``--like`` is AlphaGenome 1's prediction: only its channels are scored, so the models compare on the same rows and
channels. The read-out is ``variant_bench_ag.readout``.

Nothing is asked of the API twice, at two levels. ``--calls DIR`` (default ``$AG2_CALLS``) is a store of what the
API returned, shared by every benchmark, label and read-out: per call (model, output, condition, window, variant)
every track of both alleles within ``--keep`` bp of the read position, so another flank, track choice or read-out
later is computed from disk (``CallStore``). Under it, the read-outs of one run are cached per (site, condition) in
``OUT/pred/LABEL/cache/``, so a rerun or a larger ``--limit`` goes on where the last stopped. A condition the API
refuses (it lacks some cell types) is recorded as such and not asked again; a call its quota refuses waits and is
asked again, and ``--per-minute`` keeps a run under the quota from the start. The API key is read from
``$ALPHAGENOME_KEY_FILE`` and never printed.
"""
from __future__ import annotations

import importlib.util
import json
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np
import polars as pl
import typer

BIN = 128
low = lambda s: str(s or "").strip().lower()


def _ag1():
    spec = importlib.util.spec_from_file_location("variant_bench_ag", Path(__file__).with_name("variant_bench_ag.py"))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


class CallStore:
    """What the API returned, kept so no call is paid for twice: per call, both alleles' tracks in a window around
    the read position (``ref``, ``alt``: [bins, tracks] float32, ``lo``: the window's first base within the call's
    interval, ``resolution``), one npz under ``ROOT/MODEL/OUTPUT/CONDITION/CHROM/``; the tracks' metadata once per
    (model, output, condition) beside them. Evaluation only, as everything from AlphaGenome."""

    def __init__(self, root: Path, model: str, output: str) -> None:
        self.root = Path(root) / model / output

    def _dir(self, curie: str) -> Path:
        return self.root / curie.replace(":", "_")

    def path(self, curie: str, chrom: str, w_lo: int, context: int, pos: int, ref: str, alt: str) -> Path:
        import hashlib
        h = hashlib.sha1(f"{ref}>{alt}".encode()).hexdigest()[:12]         # alleles may be long
        return self._dir(curie) / chrom / f"{w_lo}_{context}_{pos}_{h}.npz"

    def get(self, path: Path, curie: str, need: tuple[int, int]):
        """(ref, alt, resolution, lo, metadata), or None when the call is not kept or its window does not cover
        ``need`` (bases within the interval)."""
        meta = self._dir(curie) / "tracks.parquet"
        if not (path.exists() and meta.exists()):
            return None
        try:
            with np.load(path) as z:
                lo, res, ref, alt, tracks = int(z["lo"]), int(z["resolution"]), z["ref"], z["alt"], str(z["tracks"])
        except Exception:                                                  # noqa: BLE001  an unreadable file: ask again
            return None
        m = pl.read_parquet(meta).to_pandas()
        if lo > need[0] or lo + ref.shape[0] * res < need[1] or tracks != tracks_key(m) or ref.shape[1] != len(m):
            return None                                                    # too narrow, or other tracks than kept
        return ref, alt, res, lo, m

    def put(self, path: Path, curie: str, ref: np.ndarray, alt: np.ndarray, resolution: int, lo: int, meta) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        m = self._dir(curie) / "tracks.parquet"
        mine = f"{os.getpid()}-{threading.get_ident()}-{time.time_ns()}"     # no two writers share a temporary file
        meta = meta.astype({c: str for c in meta.columns if meta[c].dtype == object})
        if not m.exists():
            tmp = m.with_name(f"tracks.{mine}.tmp")
            pl.from_pandas(meta).write_parquet(tmp)
            tmp.replace(m)
        elif tracks_key(pl.read_parquet(m).to_pandas()) != tracks_key(meta):
            raise RuntimeError(f"{m}: the API's tracks for {curie} are not the ones kept; use another --calls folder")
        tmp = path.with_name(f"{path.stem}.{mine}.tmp.npz")
        np.savez_compressed(tmp, ref=ref.astype(np.float32), alt=alt.astype(np.float32), lo=lo, resolution=resolution,
                            tracks=tracks_key(meta))
        tmp.replace(path)


def tracks_key(meta) -> str:
    """A fingerprint of a call's tracks in their order (name, strand, factor, imputation mode where present)."""
    import hashlib
    cols = [c for c in ("name", "strand", "transcription_factor", "imputation_mode") if c in meta]
    return hashlib.sha1("|".join(",".join(str(v) for v in meta[c]) for c in cols).encode()).hexdigest()[:16]


def plan_key(sites: pl.DataFrame, calls: pl.DataFrame, ids: list[str], settings: dict) -> str:
    """A fingerprint of what a label's read-out cache was made for: the sites by number and coordinates, the calls,
    the channels in order and the settings. The cache is keyed by site number, so it is only good for this plan."""
    import hashlib
    h = hashlib.sha1(json.dumps(settings, sort_keys=True).encode())
    h.update("|".join(ids).encode())
    for df, cols in ((sites, ["site", "chrom", "pos", "ref", "alt", "read", "w_lo", "flank"]),
                     (calls, ["site", "biosample", "curie"])):
        h.update(df.select(cols).sort(cols[:2]).write_csv().encode())
    return h.hexdigest()[:16]


def window_kept(rel: int, flank: int, keep: int, resolution: int, context: int) -> tuple[int, int]:
    """The bins of a call's output that are kept: ``keep`` bp each side of the read position (never less than the
    flank and two bins more), cut on the 128-bp grid the read-out sums over, within the interval. Indices into the
    output (its own resolution), half-open."""
    half, per = max(keep, flank + 2 * BIN), BIN // resolution
    return max((rel - half) // BIN, 0) * per, min((rel + half) // BIN + 1, context // BIN) * per


class Pace:
    """At most ``per_minute`` calls started a minute, over all threads (0: no limit)."""

    def __init__(self, per_minute: float) -> None:
        self.gap, self.next, self.lock = (60.0 / per_minute if per_minute else 0.0), 0.0, threading.Lock()

    def wait(self) -> None:
        if not self.gap:
            return
        with self.lock:
            at = max(self.next, time.time())
            self.next = at + self.gap
        time.sleep(max(at - time.time(), 0))


def calls_of(sites: pl.DataFrame, table: pl.DataFrame, ids: list[str], tracks: list[dict],
             curie_of: dict[str, str]) -> pl.DataFrame:
    """The calls a run makes: one per (site, biosample) among the site's rows' channels that are in ``ids``, with the
    biosample's ontology term. Columns site, chrom, pos, ref, alt, read, w_lo, flank, biosample, curie. A biosample
    with no term is left out."""
    bio = {i: low(t.get("biosample")) for i, t in zip(ids, tracks)}
    rows = (table.join(sites, on=["chrom", "pos", "ref", "alt"]).select("site", "channels")
            .explode("channels").filter(pl.col("channels").is_in(ids)))
    rows = rows.with_columns(biosample=pl.col("channels").replace_strict(bio, default=None)).drop("channels").unique()
    rows = rows.with_columns(curie=pl.col("biosample").replace_strict(curie_of, default=None)).filter(
        pl.col("curie").is_not_null())
    return sites.join(rows, on="site").sort("site", "biosample")


def columns_for(ids: list[str], tracks: list[dict], biosample: str, meta) -> tuple[dict[int, list[int]], int]:
    """For one call's track metadata ``meta`` (AlphaGenome 2's ChIP-TF tracks of one condition: rows with
    ``transcription_factor`` and ``imputation_mode``), our channels of ``biosample`` -> the matching columns, observed
    tracks first, imputed only where no observed one exists; and how many channels took imputed ones."""
    obs, imp = {}, {}
    for j, (tf, mode) in enumerate(zip(meta["transcription_factor"], meta["imputation_mode"])):
        (obs if mode == "observed" else imp).setdefault(low(tf), []).append(j)
    out, imputed = {}, 0
    for k, (i, t) in enumerate(zip(ids, tracks)):
        if low(t.get("biosample")) != biosample:
            continue
        tf = low(t.get("target"))
        if tf in obs:
            out[k] = obs[tf]
        elif tf in imp:
            out[k] = imp[tf]
            imputed += 1
    return out, imputed


def splice_columns(ids: list[str], meta) -> dict[int, list[int]]:
    """Our splice channels (``donor_plus`` ...) -> AlphaGenome 2's SPLICE_SITES columns of the same kind and strand
    (its names carry the condition before the last ``_``)."""
    at = {}
    for j, (n, st) in enumerate(zip(meta["name"], meta["strand"])):
        at.setdefault((low(str(n).rsplit("_", 1)[-1]), st), []).append(j)
    want = {"donor_plus": ("donor", "+"), "acceptor_plus": ("acceptor", "+"), "donor_minus": ("donor", "-"),
            "acceptor_minus": ("acceptor", "-")}
    return {k: at[want[i]] for k, i in enumerate(ids) if i in want and want[i] in at}


def biosample_columns(ids: list[str], tracks: list[dict], biosample: str, meta) -> dict[int, list[int]]:
    """Our channels of ``biosample`` -> every one of AlphaGenome 2's tracks of the call (one condition: DNASE's
    paired and single-ended), observed ones where there are any."""
    modes = list(meta["imputation_mode"]) if "imputation_mode" in meta else ["observed"] * len(meta)
    obs = [j for j, m in enumerate(modes) if m == "observed"] or list(range(len(modes)))
    return {k: obs for k, t in enumerate(tracks) if low(t.get("biosample")) == biosample} if obs else {}


def sites_for(AG, info: dict, sites_from: Path) -> pl.DataFrame:
    """The sites of ``sites_from``'s prediction with that run's window and flank (a flank column per site)."""
    s = AG.sites_of(Path(info["variants"]), info.get("where", ""), info.get("read_col", ""), 0, 0,
                    info.get("flank_col", ""), info.get("flank", 0)).drop("site")
    keep = pl.read_parquet(sites_from / "sites.parquet").select(AG.KEY).unique()
    s = s.join(keep, on=AG.KEY, how="semi").sort(AG.KEY).with_row_index("site")
    return AG.in_window(s, info["context"], info["edge"])


def run(out: Path, sites_from: Path, like: Path, label: str = "alphagenome2-all-folds", model: str = "all-folds",
        workers: int = 4, limit: int = 0, ag_dir: Path | None = None, client=None, head: str = "chiptf",
        cells: str = "", condition: str = "", calls_dir: Path | None = None, keep: int = 2048,
        per_minute: float = 0, quota_wait: float = 30.0) -> None:
    """The run; ``client`` stands in for the API in tests."""
    import re

    AG = _ag1()
    ours = json.loads((sites_from / "index.json").read_text())
    ag1 = json.loads((like / "index.json").read_text())
    ids = list(ag1["ids"])
    if head == "splice":
        tracks = [{} for _ in ids]
    else:
        rec = json.loads((Path(ag1["store"]) / "binned.json").read_text())
        tracks = [dict(zip(rec["ids"], rec["tracks"]))[i] for i in ids]
    ag_dir = ag_dir or Path(os.environ["AG_DIR"])
    dump = pl.read_parquet(ag_dir / "meta" / "ag_human_tracks.parquet")
    curie_of = {low(b): c for b, c in dump.filter(pl.col("ontology_curie").is_not_null())
                .select("biosample_name", "ontology_curie").unique("biosample_name").iter_rows()}
    sites = sites_for(AG, ours, sites_from)
    if head == "chiptf":
        table = pl.read_parquet(ours["variants"])
        if ours.get("where"):
            table = table.filter(pl.sql_expr(ours["where"]))
        calls = calls_of(sites, table, ids, tracks, curie_of)
    elif head == "splice":
        if not condition:
            raise typer.BadParameter("--head splice needs --condition (the assay's cell)")
        calls = sites.with_columns(biosample=pl.lit(low(condition)), curie=pl.lit(condition))
    else:
        bios = sorted({low(t.get("biosample")) for t in tracks if re.search(cells or ".", str(t.get("biosample", "")))})
        bios = [b for b in bios if b in curie_of]
        calls = sites.join(pl.DataFrame(dict(biosample=bios, curie=[curie_of[b] for b in bios]),
                                        schema=dict(biosample=pl.Utf8, curie=pl.Utf8)), how="cross").sort("site", "biosample")
    n_calls = calls.height
    dest = out / "pred" / label
    (dest / "cache").mkdir(parents=True, exist_ok=True)
    plan = plan_key(sites, calls, ids, dict(head=head, model=model, context=ours["context"], edge=ours["edge"]))
    mark = dest / "cache" / "plan.txt"
    if mark.exists() and mark.read_text().strip() != plan:
        raise typer.BadParameter(f"{dest}/cache was made for other sites, channels or settings: use another --label")
    if not mark.exists():
        if any((dest / "cache").glob("*.parquet")):
            typer.echo(f"{label}: a cache from before plans were recorded is taken as this plan's")
        mark.write_text(plan)
    if limit:
        calls = calls.head(limit)
    done = {}
    for f in sorted((dest / "cache").glob("*.parquet")):
        for s, b, k, r, a in pl.read_parquet(f).iter_rows():
            done.setdefault((s, b), []).append((k, r, a))
    todo = calls.filter(~pl.struct("site", "biosample").map_elements(lambda x: (x["site"], x["biosample"]) in done,
                                                                    return_dtype=pl.Boolean))
    typer.echo(f"{label}: {sites.height} sites, {n_calls} calls (site x biosample), {len(ids)} channels; "
               f"{calls.height - todo.height} cached, {todo.height} to call")
    if client is None:
        from alphagenome.models.v2 import dna_client as dc
        client = dc.create(Path(os.environ.get("ALPHAGENOME_KEY_FILE", Path.home() / ".config/kron-fm/alphagenome.key")
                                ).read_text().strip(),
                           model_version=getattr(dc.ModelVersion, model.upper().replace("-", "_")))
    from alphagenome.data import genome
    from alphagenome.models.v2 import dna_output
    out_name = {"chiptf": "CHIP_TF", "dnase196b": "DNASE", "splice": "SPLICE_SITES"}[head]
    otype = getattr(dna_output.OutputType, out_name)
    binary = head == "splice"
    lock, buf, stats = threading.Lock(), [], dict(imputed=0, empty=0, failed=0, seconds=[], unsupported=set(),
                                                  stored=0, quota_waits=0, invalid=0)
    calls_dir = calls_dir or (Path(os.environ["AG2_CALLS"]) if os.environ.get("AG2_CALLS") else None)
    kept_calls = CallStore(calls_dir, model, out_name) if calls_dir else None
    pace = Pace(per_minute)
    key_of = lambda r: kept_calls.path(r["curie"], r["chrom"], r["w_lo"], ours["context"], r["pos"], r["ref"], r["alt"])

    def flush():
        nonlocal buf
        if buf:
            name = dest / "cache" / f"{time.time_ns()}.parquet"
            pl.DataFrame(buf, schema=dict(site=pl.UInt32, biosample=pl.Utf8, channel=pl.Int64, ref=pl.Float32,
                                          alt=pl.Float32), orient="row").write_parquet(name.with_suffix(".tmp"))
            name.with_suffix(".tmp").replace(name)                         # whole or not there
            buf = []

    def call(r: dict):
        """One site and condition: from the store of calls when it is there, else from the API (and into the
        store). Returns the row, (ref, alt, resolution, lo, metadata) or "unsupported" or None, and the seconds."""
        lo, rel = r["w_lo"], r["read"] - r["w_lo"]
        if kept_calls is not None:
            had = kept_calls.get(key_of(r), r["curie"], (max(rel - r["flank"], 0), min(rel + r["flank"] + 1, ours["context"])))
            if had is not None:
                return r, had, -1.0
        iv = genome.Interval(r["chrom"], lo, lo + ours["context"])
        var = genome.Variant(r["chrom"], r["pos"] + 1, r["ref"], r["alt"])          # AlphaGenome's are 1-based
        t0, attempt, waits = time.time(), 0, 0
        while True:
            pace.wait()
            try:
                o = client.predict_variant(iv, var, requested_outputs=[otype], condition=r["curie"])
                break
            except Exception as ex:                                                  # noqa: BLE001
                if "INVALID_ARGUMENT" in str(ex):
                    if "condition" in str(ex).lower() and r["w_lo"] >= 0:            # a cell type it lacks
                        return r, "unsupported", 0.0
                    with lock:                                                       # the request itself: not kept
                        if not stats["invalid"]:
                            typer.echo(f"invalid request, site {r['site']} {r['curie']}: {str(ex)[:600]}")
                        stats["invalid"] += 1
                    return r, None, 0.0
                if "RESOURCE_EXHAUSTED" in str(ex) and waits < 20:                   # the quota: wait, ask again
                    with lock:
                        if not stats["quota_waits"]:
                            typer.echo(f"quota: {str(ex)[:600]}")
                        stats["quota_waits"] += 1
                    waits += 1
                    time.sleep(quota_wait)
                    continue
                if attempt == 4:
                    typer.echo(f"site {r['site']} {r['curie']}: failed ({type(ex).__name__}: {str(ex)[:160]})")
                    return r, None, 0.0
                time.sleep(2 ** attempt)
                attempt += 1
        ref, alt = getattr(o.reference, out_name.lower()), getattr(o.alternate, out_name.lower())
        a, b = window_kept(rel, r["flank"], keep, ref.resolution, ours["context"])
        got = (np.asarray(ref.values, np.float32)[a:b].copy(), np.asarray(alt.values, np.float32)[a:b].copy(),
               int(ref.resolution), a * int(ref.resolution), ref.metadata.reset_index(drop=True))
        if kept_calls is not None:
            kept_calls.put(key_of(r), r["curie"], *got)
        return r, got, time.time() - t0

    def results():
        """Calls in batches, each response dropped once read: a list of every future kept them all (8 MB a call)."""
        rows, step = list(todo.iter_rows(named=True)), max(workers, 1) * 8
        with ThreadPoolExecutor(max(workers, 1)) as pool:
            for b in range(0, len(rows), step):
                futs = [pool.submit(call, r) for r in rows[b:b + step]]
                for f in as_completed(futs):
                    yield f.result()
                del futs

    flushed = time.time()
    for n, (r, o, sec) in enumerate(results()):
        with lock:
            if o is None:
                stats["failed"] += 1
                continue
            if o == "unsupported":                                    # cached, so a rerun does not ask again
                stats["unsupported"].add(r["curie"])
                buf.append((r["site"], r["biosample"], -2, np.nan, np.nan))
                continue
            if sec < 0:
                stats["stored"] += 1
            else:
                stats["seconds"].append(sec)
            ref, alt, res, lo, meta = o
            if head == "chiptf":
                cols, imputed = columns_for(ids, tracks, r["biosample"], meta)
            elif binary:
                cols, imputed = splice_columns(ids, meta), 0
            else:
                cols, imputed = biosample_columns(ids, tracks, r["biosample"], meta), 0
            stats["imputed"] += imputed
            if not cols:
                stats["empty"] += 1
                buf.append((r["site"], r["biosample"], -1, np.nan, np.nan))  # called, nothing matched
            rel = r["read"] - r["w_lo"] - lo                           # within the kept window
            def values(x):
                v = np.asarray(x, np.float32)
                if binary:                                                 # probabilities -> logits, as for v1
                    v = np.clip(v, 1e-6, 1 - 1e-6)
                    v = np.log(v / (1 - v))
                return v
            pr = AG.readout(values(ref), res, rel, r["flank"], binary)
            pa = AG.readout(values(alt), res, rel, r["flank"], binary)
            for k, c in cols.items():
                buf.append((r["site"], r["biosample"], k, float(pr[c].mean()), float(pa[c].mean())))
            if len(buf) >= 5000 or time.time() - flushed > 60:     # a crash loses a minute of calls at most
                flush()
                flushed = time.time()
            if n % 200 == 0:
                typer.echo(f"call {n + 1}/{todo.height}, {sec:.2f} s")
    flush()

    got = pl.concat([pl.read_parquet(f) for f in sorted((dest / "cache").glob("*.parquet"))]) if any(
        (dest / "cache").glob("*.parquet")) else pl.DataFrame(schema=dict(site=pl.UInt32, biosample=pl.Utf8,
                                                                          channel=pl.Int64, ref=pl.Float32, alt=pl.Float32))
    got_all = got
    got = got.filter(pl.col("channel") >= 0).unique(["site", "channel"])
    kept = sites.filter(pl.col("site").is_in(got["site"].unique().implode())).sort("site")
    at = {s: i for i, s in enumerate(kept["site"].to_list())}
    ref_out = np.full((kept.height, len(ids)), np.nan, np.float32)
    alt_out = np.full((kept.height, len(ids)), np.nan, np.float32)
    row = np.array([at[s] for s in got["site"].to_list()], dtype=np.int64)
    ch = got["channel"].to_numpy()
    ref_out[row, ch], alt_out[row, ch] = got["ref"].to_numpy(), got["alt"].to_numpy()
    np.save(dest / "ref.npy", ref_out)
    np.save(dest / "alt.npy", alt_out)
    kept.drop("w_lo", "flank").write_parquet(dest / "sites.parquet")
    secs = stats["seconds"]
    missing = calls.join(got_all.select("site", "biosample").unique(), on=["site", "biosample"], how="anti").height
    info = dict(label=label, kind="AlphaGenome", source=f"alphagenome2-{model} (API)", step=-1, head=head,
                store=ag1["store"], from_store=ag1.get("from_store"), ids=ids, ag_output=out_name, cells=cells,
                condition=condition, context=ours["context"], edge=ours["edge"], flank=ours.get("flank", 0),
                flank_col=ours.get("flank_col", ""), where=ours.get("where", ""), read_col=ours.get("read_col", ""),
                variants=ours["variants"], genome="hg38", sites_from=str(sites_from), like=str(like),
                calls=n_calls, calls_this_run=todo.height, failed_this_run=stats["failed"],
                calls_dir=str(calls_dir) if calls_dir else None, keep=keep, from_calls_dir_this_run=stats["stored"],
                quota_waits_this_run=stats["quota_waits"], invalid_requests_this_run=stats["invalid"],
                calls_without_an_answer=missing, complete=not missing and not limit,
                channels_imputed_this_run=stats["imputed"], conditions_unsupported=sorted(stats["unsupported"] | set(
                    calls.join(got_all.filter(pl.col("channel") == -2).select("site", "biosample").unique(),
                               on=["site", "biosample"])["curie"].to_list())), calls_matching_nothing_this_run=stats["empty"],
                sites_scored=kept.height, seconds_per_call_median=round(float(np.median(secs)), 3) if secs else None,
                note="evaluation only; AlphaGenome 2 through the API, one condition per call; AlphaGenome units "
                     "(summed over the flank's 128-bp bins)")
    (dest / "index.json").write_text(json.dumps(info, indent=1))
    typer.echo(f"done: {label}, {kept.height} sites, {len(got)} site channels; this run {todo.height} calls, "
               f"{stats['stored']} of them from the store of calls, {stats['failed']} failed, "
               f"{missing} calls still without an answer, {stats['quota_waits']} quota waits, {stats['imputed']} imputed channels, median {info['seconds_per_call_median']} s")


def main(out: Path, sites_from: Path = typer.Option(..., help="one of our models' ASB prediction folder"),
         like: Path = typer.Option(..., help="AlphaGenome 1's ASB prediction folder: its channels are scored"),
         label: str = "alphagenome2-all-folds", model: str = typer.Option("all-folds", help="all-folds | fold-1"),
         workers: int = 4, limit: int = typer.Option(0, help="the first N calls only (a smoke run)"),
         ag_dir: Path = typer.Option(None, help="AlphaGenome 1's folder, for its track dump (biosample -> ontology "
                                                "term; default $AG_DIR)"),
         head: str = typer.Option("chiptf", help="chiptf | dnase196b | splice"),
         cells: str = typer.Option("", help="dnase196b: a regex on the biosamples called (default: all)"),
         condition: str = typer.Option("", help="splice: the assay's cell, an ontology term"),
         calls: Path = typer.Option(None, help="the store of what the API returned, shared by every benchmark and "
                                               "read-out (default $AG2_CALLS; none: no store)"),
         keep: int = typer.Option(2048, help="bp kept each side of the read position in the store of calls"),
         per_minute: float = typer.Option(0, help="at most this many calls a minute (0: no limit)")) -> None:
    run(out, sites_from, like, label, model, workers, limit, ag_dir, head=head, cells=cells, condition=condition,
        calls_dir=calls, keep=keep, per_minute=per_minute)


if __name__ == "__main__":
    typer.run(main)
