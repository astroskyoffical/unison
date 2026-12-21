"""Claude Code Stop hook: local reviewer pass on changed source code.

Exit 0: nothing to review, reviewer missing, SKIP_STOP_REVIEW=1, approved,
        or the 2-rounds-per-commit cap is used up.
Exit 2: reviewer said VERDICT: REVISE; its feedback goes to stderr, which
        Claude Code feeds back to Claude so it can fix things and stop again.
"""
import hashlib
import json
import os
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import common as C  # noqa: E402

MAX_ROUNDS = 2
SHOT_DIRS = ["shots", ".claude/screenshots"]
SHOT_AGE_S = 1800


def changed_source():
    _, tracked, _ = C.run(["git", "diff", "HEAD", "--name-only"])
    _, untracked, _ = C.run(["git", "ls-files", "--others", "--exclude-standard"])
    names = [n for n in (tracked.split() + untracked.split()) if Path(n).suffix.lower() in C.SOURCE_EXT]
    return [n for n in names if not n.startswith("docs/")]


def recent_screenshot():
    best = None
    for d in SHOT_DIRS:
        p = C.ROOT / d
        if not p.is_dir():
            continue
        for f in p.glob("*.png"):
            age = time.time() - f.stat().st_mtime
            if age < SHOT_AGE_S and (best is None or f.stat().st_mtime > best.stat().st_mtime):
                best = f
    return str(best) if best else None


def main():
    try:
        sys.stdin.read()  # hook payload; not needed beyond draining it
    except Exception:
        pass
    if os.environ.get("SKIP_STOP_REVIEW") == "1":
        return 0
    files = changed_source()
    if not files or not C.reviewer_available("agy"):
        return 0
    _, head, _ = C.run(["git", "rev-parse", "HEAD"])
    head = head.strip() or "no-commit"
    diff = C.git_diff()
    digest = hashlib.sha1(diff.encode("utf-8", "replace")).hexdigest()
    state = {}
    if C.STATE_FILE.exists():
        try:
            state = json.loads(C.STATE_FILE.read_text(encoding="utf-8"))
        except json.JSONDecodeError:
            state = {}
    entry = state.get(head, {"rounds": 0, "last_digest": ""})
    if entry["rounds"] >= MAX_ROUNDS or entry["last_digest"] == digest:
        return 0  # cap reached, or this exact diff was already reviewed
    body = "## Changed files\n\n%s\n\n## Diff against HEAD\n\n```diff\n%s\n```\n" % ("\n".join(files), diff)
    prompt = C.build_prompt("Stop-hook review of uncommitted work (round %d of %d for this commit). "
                            "Flag real bugs, missing regression tests and owner-directive breaks only."
                            % (entry["rounds"] + 1, MAX_ROUNDS), body, recent_screenshot())
    ok, text = C.ask(prompt, "agy", timeout=880)
    entry = {"rounds": entry["rounds"] + 1, "last_digest": digest}
    state = {head: entry}  # keep only the current commit
    C.STATE_FILE.parent.mkdir(parents=True, exist_ok=True)
    C.STATE_FILE.write_text(json.dumps(state), encoding="utf-8")
    if not ok:
        return 0  # reviewer broke; don't block Claude on tooling trouble
    v = C.verdict(text)
    C.log_review("stop_hook", "round %d %s" % (entry["rounds"], v), "agy", text)
    if v == "REVISE":
        sys.stderr.write("Local reviewer (agy) asked for changes:\n\n%s\n" % text)
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
