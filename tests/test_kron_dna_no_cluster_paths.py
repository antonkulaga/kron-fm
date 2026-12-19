"""No tracked Python file names this machine's account or home directory.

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
LOOK_IN = ("scripts", "src", "tests")

# 19 Dec 2026: jepa_tracks.py's BENCH constant holds a scratch directory. It is left for now because the
# redesign run's probe reads it tonight and changing a path constant under a run in flight is the fault
# that cost a cancelled job this morning. To be taken off this list once that run's verdict is read.
#
# The eight under scripts/kron_dna/runs/ are the dna-trainer's launchers and board (df1adaf, 11 Dec), not
# this seat's files to edit. Reported to that seat; they come off as that seat clears them.
KNOWN = {
    "scripts/kron_dna/jepa_tracks.py",
    "scripts/kron_dna/runs/agboard/eqtl_ag.py",
    "scripts/kron_dna/runs/agboard/eqtl_ours.py",
    "scripts/kron_dna/runs/agboard/prep.py",
    "scripts/kron_dna/runs/board/newest.py",
    "scripts/kron_dna/runs/board/render.py",
    "scripts/kron_dna/runs/panel/eqtl_local.py",
    "scripts/kron_dna/runs/splicetower/mkargs.py",
}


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
        for f in sorted((ROOT / folder).rglob("*.py")):
            if ".worktrees" in f.parts or ".venv" in f.parts:
                continue                 # a worktree is another checkout, not this commit's content
            if carries_it(f, needle):
                found.add(str(f.relative_to(ROOT)))
    return found


def test_no_tracked_python_file_names_this_account():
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


def test_there_is_something_to_scan():
    assert sum(1 for f in (ROOT / "scripts").rglob("*.py") if ".worktrees" not in f.parts) > 10
