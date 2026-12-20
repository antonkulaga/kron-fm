"""(11 Dec, Anton 649256540: "The benchmark table must update itself to be last message on benchmark topic")
Prints the id of the newest message in #kron-fm>genomic benchmarks and whether this seat sent it: "mine ID" | "other ID".
Reads through the kit's Zulip plugin with the account the seat's watchdog holds (read only)."""
import glob, json, os, re, sys
from pathlib import Path
K = sorted((p for p in glob.glob(str(Path.home() / ".claude/plugins/cache/agent-seat-blueprints/seats/0.1.*")) if "tmp" not in p),
           key=lambda p: [int(x) for x in re.findall(r"\d+", p.rsplit("/", 1)[1])])[-1]
sys.path.insert(0, f"{K}/drivers/zulip"); sys.path.insert(0, f"{K}/classes/base")
import plugin
acct, api = plugin._held(Path(f"/run/user/{os.getuid()}/agent-seat-blueprints/kron-fm"), "dna-trainer")
narrow = [{"operator": "channel", "operand": "kron-fm"}, {"operator": "topic", "operand": "genomic benchmarks"}]
r = api.call("GET", "/messages", {"anchor": "newest", "num_before": 1, "num_after": 0, "narrow": narrow, "apply_markdown": False}, timeout=15)
m = (r.get("messages") or [None])[-1]
if r.get("result") != "success" or m is None:
    sys.exit(f"newest: no answer: {r.get('msg')}")
print(("mine" if m.get("sender_id") == acct["me"] else "other"), m["id"])
