"""No tracked script, list or note under the code folders names this machine's account or home directory.

A public commit must not carry a cluster account, a host or a private absolute path, and the check for it
has been my own eyes on a diff, which missed two files today. This does the scan instead.

**The pattern is derived, never written down.** The test reads the account from the home directory at run
time and looks for that, so the file itself names no account and the check works unchanged on any machine
and for any user. Writing the string here to search for it would commit the very thing it forbids.

**The exception list only shrinks.** A file on it is a known leak with a reason and a date, and the test
fails both when a new file appears and when a listed one is cleaned without being taken off the list, so
the list cannot quietly become a place where leaks live.
"""
from __future__ import annotations

from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# From 20 Dec `docs` too. The auto-mode classifier refused a commit to a seat's notes for sensitive
# information and was right: four absolute scratch paths were going into a tracked file in a public
# repository, and the scan read only the code folders, so nothing here would ever have caught it.
LOOK_IN = ("scripts", "src", "tests", "docs")
# Python, and from 20 Dec the launchers beside it: the shell and SLURM scripts, the lists they read and their notes.
# The first scan read `*.py` only, and 132 such files under scripts/kron_dna/runs/ named the account unseen.
SUFFIXES = (".py", ".sh", ".sbatch", ".txt", ".md")

# jepa_tracks.py came off this list the same evening, once the redesign run's verdict had been read: its
# BENCH constant is now `bench()`, from $KRON_DNA_BENCH.
#
# The seven under scripts/kron_dna/runs/ (the dna-trainer's launchers and board, df1adaf, 11 Dec) came off on
# 20 Dec: their folders are read from $KRON_FM_DATA (kron_core.paths) and $KRON_DNA_BENCH. The list is empty.
# 20 Dec, when `docs` joined the scan: two files there name the account and neither is this seat's to edit.
# DNA_BUILDER.md is a priming, changed only through `change-priming`; DNA_TRAINER_NOTES.md is another seat's
# notes. Both owners told; they come off as each is cleared.
# 21 Dec: DNA_TRAINER_NOTES.md came off, its seat having cleared it (the merge of dna-builder into main).
KNOWN: set = {"docs/seats/DNA_BUILDER.md"}


def account() -> str:
    """This machine's account name, from the home directory rather than from a literal in this file."""
    return Path.home().name


def carries_it(path: Path, needle: str) -> bool:
    try:
        return needle in path.read_text(errors="ignore")
    except OSError:
        return False


def offenders() -> set:
    needle = account()
    if len(needle) < 4:
        return set()                     # too short to search for without false matches
    found = set()
    for folder in LOOK_IN:
        for f in sorted(f for f in (ROOT / folder).rglob("*") if f.suffix in SUFFIXES and f.is_file()):
            inside = f.relative_to(ROOT).parts   # relative: the checkout itself may be a worktree under .worktrees/
            if ".worktrees" in inside or ".venv" in inside:
                continue                 # a worktree is another checkout, not this commit's content
            if carries_it(f, needle):
                found.add(str(f.relative_to(ROOT)))
    return found


def test_no_tracked_file_names_this_account():
    found = offenders()
    new = found - KNOWN
    assert not new, ("these files name this machine's account, which must not be committed: "
                     + ", ".join(sorted(new)))


def test_the_exception_list_has_not_gone_stale():
    """A file that was cleaned comes off the list in the same change, so the list only ever shrinks."""
    found = offenders()
    stale = KNOWN - found
    assert not stale, ("these are no longer leaking and should be taken off KNOWN: " + ", ".join(sorted(stale)))


def test_the_scan_finds_a_planted_path(tmp_path):
    """The scan is checked against a file it should catch, so a passing run means it looked rather than
    that it found nothing to look at."""
    planted = tmp_path / "x.py"
    planted.write_text(f'ROOT = "/data/{account()}/scratch/thing"\n')
    assert carries_it(planted, account())
    clean = tmp_path / "y.py"
    clean.write_text('ROOT = os.environ["KRON_FM_DATA"]\n')
    assert not carries_it(clean, account())


def test_the_scan_reads_launchers_and_lists(tmp_path, monkeypatch):
    """A shell script, a SLURM script and a list with the account in them are each found, in a folder the
    scan looks in; a file of another kind beside them is left alone."""
    import sys
    me = sys.modules[__name__]
    (tmp_path / "scripts" / "runs").mkdir(parents=True)
    for name in ("a.sh", "b.sbatch", "c.txt", "d.md", "e.bin"):
        (tmp_path / "scripts" / "runs" / name).write_text(f"OUT=/data/{account()}/scratch/thing\n")
    (tmp_path / "scripts" / "runs" / "f.sh").write_text("OUT=$KRON_DNA_BENCH/thing\n")
    monkeypatch.setattr(me, "ROOT", tmp_path)
    monkeypatch.setattr(me, "LOOK_IN", ("scripts",))
    assert offenders() == {f"scripts/runs/{n}" for n in ("a.sh", "b.sbatch", "c.txt", "d.md")}


def test_there_is_something_of_every_kind_to_scan():
    """Per suffix, not in total. The first scan read `*.py` alone and passed while 132 launchers beside
    them named the account; a count that pools the kinds together would have passed then too, because the
    Python files were there. A suffix the repository has nothing of is the one to notice, since it is
    indistinguishable from a suffix the scan has stopped reading."""
    seen = {s: 0 for s in SUFFIXES}
    for folder in LOOK_IN:
        for f in (ROOT / folder).rglob("*"):
            if f.suffix in seen and f.is_file() and ".worktrees" not in f.relative_to(ROOT).parts:
                seen[f.suffix] += 1
    empty = [s for s, n in seen.items() if n == 0]
    assert not empty, (f"nothing with {', '.join(empty)} under {', '.join(LOOK_IN)}: either the repository "
                       f"has none, and the suffix is pointless, or the scan has stopped reading them")
    assert seen[".py"] > 10
