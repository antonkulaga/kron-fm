"""Keep a copy of a run's checkpoint at chosen steps, judged by the step written inside the file.

    python scripts/kron_dna/runs/keep_step.py RUN_DIR K [K ...] [--ema]

The launchers' keeper loop read the last ``step N`` line of ``train.log`` and, once N had reached K, slept 180 s and
copied ``checkpoint.pt`` to ``checkpoint-step<K>.pt``. With checkpoints written between evaluations, or at a restart
soon after a missed copy, ``checkpoint.pt`` can already hold a later step by then, and a later step's weights landed
under the step-K name. The ``step`` key inside a checkpoint is always right, so this reads that instead.

For each K with no ``checkpoint-step<K>.pt`` yet, one line is printed and at most one copy made:

    kept checkpoint-step<K>.pt (step K, N bytes)       the file held step K; copied and verified
    not yet: checkpoint.pt holds step S < K
    missed: checkpoint.pt holds step S > K             that copy can no longer be made
    exists: checkpoint-step<K>.pt                      never overwritten
    no step: checkpoint.pt (<why>)                     missing, half written or not a checkpoint
    failed: checkpoint-step<K>.pt (<why>)              the copy could not be written or verified; nothing is left

With ``--ema`` the same for ``checkpoint-ema.pt`` to ``checkpoint-ema-step<K>.pt``, each file judged by its own inner
step. The exit status is always 0, so a keeper loop can call it every two minutes.

**The step is read without torch and without the tensors.** ``torch.save`` writes a zip archive whose ``data.pkl``
entry is the pickled dictionary with every tensor's bytes replaced by a reference to another entry. Only that entry
is unpickled, with every class but the plain containers replaced by a stand-in and every tensor reference by
``None``: nothing of the checkpoint's code runs and no weight is read. A file in the old (non-zip) format gives
"no step".

**One file is read, whatever the trainer does meanwhile.** The trainer writes ``checkpoint.pt.tmp`` and renames it
over ``checkpoint.pt``; it never writes into the existing file. The source is opened once, and the step and every
copied byte are read from that one open handle: a rename over the name makes the name point to a new file, while the
open handle keeps the old one, whole, until it is closed. (A hard link would hold the old file as well, but not every
filesystem allows one and a killed keeper would leave the link behind.) The copy goes to a ``.part`` name in the run
folder, is flushed to disk, has its own inner step read back, and only then takes its final name, by a hard link that
fails when the name exists (a rename where the filesystem has no links), so no reader ever sees a partial or
wrong-step ``checkpoint-step<K>.pt``.

The keeper loop for a launcher (``$P`` the Python, ``$W`` the checkout, ``$OUT`` the run folder); it prints a kept,
missed or failed copy once and nothing else, and makes no guess about when the checkpoint is written:

    ( declare -A said; while sleep 120; do
        while IFS= read -r line; do
          set -- $line; key="$1 $2 ${line##* }"
          case $1 in kept|missed:|failed:) [ -n "${said[$key]:-}" ] || { echo "$line"; said[$key]=1; } ;; esac
        done < <($P $W/scripts/kron_dna/runs/keep_step.py $OUT $(seq 175000 5000 380000) --ema)
      done ) &
    KEEP=$!

A step is kept only while ``checkpoint.pt`` holds it: checkpoints written less than about two minutes apart can be
missed, and the "missed" line says so. This file imports nothing of the package, so it runs from any checkout.
"""
from __future__ import annotations

import collections
import os
import pickle
import shutil
import sys
import time
import zipfile
from pathlib import Path
from typing import BinaryIO, Iterable, Union

STALE_PART_SECONDS = 3600


class _Stub:
    """Stands in for every class and function a checkpoint's pickle names: accepts anything, does nothing."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        return _Stub()

    def __setstate__(self, state):
        pass

    def __setitem__(self, key, value):
        pass

    def append(self, item):
        pass

    def extend(self, items):
        pass


class _StepUnpickler(pickle.Unpickler):
    """Builds the checkpoint's dictionary with no tensor in it: storages are None, other objects are stubs."""

    def find_class(self, module, name):
        if (module, name) == ("collections", "OrderedDict"):
            return collections.OrderedDict
        return _Stub

    def persistent_load(self, pid):
        return None


def inner_step(source: Union[str, Path, BinaryIO]) -> int:
    """The ``step`` key of a checkpoint saved by ``torch.save`` (zip format), from its ``data.pkl`` entry alone.

    ``source`` is a path or an open binary file. Raises ``ValueError`` when the file is not such a checkpoint, is
    half written, or holds no integer step; ``OSError`` when it cannot be read.
    """
    try:
        with zipfile.ZipFile(source) as archive:
            names = [n for n in archive.namelist() if n == "data.pkl" or n.endswith("/data.pkl")]
            if len(names) != 1:
                raise ValueError("no data.pkl entry")
            with archive.open(names[0]) as entry:
                obj = _StepUnpickler(entry).load()
    except zipfile.BadZipFile as error:
        raise ValueError(f"not a complete zip checkpoint: {error}") from error
    except (pickle.UnpicklingError, EOFError, AttributeError, IndexError, KeyError, TypeError) as error:
        raise ValueError(f"data.pkl could not be read: {type(error).__name__}: {error}") from error
    step = obj.get("step") if isinstance(obj, dict) else None
    if isinstance(step, bool) or not isinstance(step, int):
        raise ValueError("no integer step key")
    return step


def _why(error: BaseException) -> str:
    return f"{type(error).__name__}: {error}".replace("\n", " ")[:200]


def _publish(part: Path, dest: Path) -> None:
    """Give ``part`` the name ``dest`` without ever replacing an existing ``dest``."""
    try:
        os.link(part, dest)                 # atomic, and FileExistsError when the name is taken
    except FileExistsError:
        raise
    except OSError:                         # a filesystem without hard links
        if dest.exists():
            raise FileExistsError(str(dest)) from None
        os.rename(part, dest)
        return
    os.unlink(part)


def _clear_stale_parts(dest: Path) -> None:
    """Remove ``.part`` files a killed keeper left for this copy, once they are old enough not to be in use."""
    for old in dest.parent.glob(dest.name + ".*.part"):
        try:
            if time.time() - old.stat().st_mtime > STALE_PART_SECONDS:
                old.unlink()
        except OSError:
            pass


def keep_one(source: Path, dest_of, steps: Iterable[int]) -> list[str]:
    """Judge one checkpoint file against each wanted step; returns the lines to print. Never raises."""
    steps = list(steps)
    lines, todo = [], []
    for k in steps:
        if os.path.lexists(dest_of(k)):
            lines.append(f"exists: {dest_of(k).name}")
        else:
            todo.append(k)
    if not todo:
        return lines
    try:
        handle = open(source, "rb")
    except OSError as error:
        return lines + [f"no step: {source.name} ({_why(error)})" for _ in todo]
    with handle:
        try:
            step = inner_step(handle)
        except (ValueError, OSError) as error:
            return lines + [f"no step: {source.name} ({_why(error)})" for _ in todo]
        for k in todo:
            if step < k:
                lines.append(f"not yet: {source.name} holds step {step} < {k}")
            elif step > k:
                lines.append(f"missed: {source.name} holds step {step} > {k}")
            else:
                lines.append(_copy_verified(handle, dest_of(k), k))
    return lines


def _copy_verified(handle: BinaryIO, dest: Path, k: int) -> str:
    """Copy the open source to ``dest`` through a ``.part`` file, verify the copy's inner step, then name it."""
    part = dest.with_name(f"{dest.name}.{os.getpid()}.part")
    try:
        _clear_stale_parts(dest)
        handle.seek(0)
        with open(part, "xb") as out:
            shutil.copyfileobj(handle, out, 8 << 20)
            out.flush()
            os.fsync(out.fileno())
        size = part.stat().st_size
        if size != os.fstat(handle.fileno()).st_size:
            raise ValueError(f"copied {size} bytes of {os.fstat(handle.fileno()).st_size}")
        copied = inner_step(part)
        if copied != k:
            raise ValueError(f"the copy holds step {copied}, not {k}")
        _publish(part, dest)
        return f"kept {dest.name} (step {k}, {size} bytes)"
    except FileExistsError:
        return f"exists: {dest.name}"
    except Exception as error:                      # a keeper loop must never die of one bad copy
        return f"failed: {dest.name} ({_why(error)})"
    finally:
        try:
            part.unlink()
        except OSError:
            pass


def keep_steps(run_dir: Union[str, Path], steps: Iterable[int], ema: bool = False) -> list[str]:
    """Keep ``checkpoint.pt`` (and with ``ema`` ``checkpoint-ema.pt``) of ``run_dir`` at each of ``steps`` it holds now.

    Returns one line per file and step (see the module's text for the wording). Never raises and never overwrites.
    """
    run_dir, steps = Path(run_dir), list(steps)
    lines = keep_one(run_dir / "checkpoint.pt", lambda k: run_dir / f"checkpoint-step{k}.pt", steps)
    if ema:
        lines += keep_one(run_dir / "checkpoint-ema.pt", lambda k: run_dir / f"checkpoint-ema-step{k}.pt", steps)
    return lines


def main(argv: list[str]) -> int:
    args = [a for a in argv if a != "--ema"]
    try:
        if len(args) < 2 or any(a.startswith("-") for a in args):
            raise ValueError("usage: keep_step.py RUN_DIR K [K ...] [--ema]")
        steps = [int(a) for a in args[1:]]
    except ValueError as error:
        print(f"nothing done: {error}")
        return 0
    try:
        for line in keep_steps(args[0], steps, ema="--ema" in argv):
            print(line)
    except Exception as error:                      # belt and braces: the loop that calls this must go on
        print(f"nothing done: {_why(error)}")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
