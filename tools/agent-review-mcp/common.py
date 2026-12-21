"""Shared bits for the review bridge (server.py) and the Stop hook (stop_hook.py).

Python stdlib only. Reviewers are local CLIs (agy by default), so no API keys
and no extra spend. The full prompt always goes into a gitignored temp file and
the CLI only gets a short instruction to read it: Windows caps a command line
at about 32 KB and diffs blow past that.
"""
import datetime
import json
import os
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
PROMPT_FILE = ROOT / ".claude" / ".review_prompt.tmp"
STATE_FILE = ROOT / ".claude" / ".review_state.json"
REVIEW_LOG = ROOT / "docs" / "REVIEW_LOG.md"
CONTEXT_DOC = ROOT / "docs" / "COLLAB_CONTEXT.md"
REVIEWERS_FILE = Path(__file__).with_name("reviewers.json")
LOG_TAIL_CHARS = 12000
MAX_DIFF_CHARS = 200000
SOURCE_EXT = {".rs", ".py", ".ps1", ".slint", ".comp", ".glsl", ".toml", ".yml", ".yaml", ".json", ".cmd"}

INSTRUCTION = ("Read the file {path} (it is the full review request) and answer it. "
               "Do not edit any files. End your answer with exactly one line: "
               "VERDICT: APPROVE or VERDICT: REVISE")


def run(cmd, timeout=120, cwd=ROOT):
    """Run a command, return (exit code, stdout, stderr). Never raises on a bad exit."""
    try:
        p = subprocess.run(cmd, cwd=cwd, capture_output=True, text=True, encoding="utf-8",
                           errors="replace", timeout=timeout)
        return p.returncode, p.stdout, p.stderr
    except FileNotFoundError as e:
        return 127, "", str(e)
    except subprocess.TimeoutExpired:
        return 124, "", "timed out after %ss" % timeout


def reviewers():
    """Name -> argv template. {instruction} is replaced by the short read-this-file line.
    Add another local CLI (codex, gemini, ...) in reviewers.json, no code change needed."""
    return json.loads(REVIEWERS_FILE.read_text(encoding="utf-8"))


def find_exe(name):
    hit = shutil.which(name)
    if hit:
        return hit
    if name == "agy":
        cand = Path(os.environ.get("LOCALAPPDATA", "")) / "agy" / "bin" / "agy.exe"
        if cand.exists():
            return str(cand)
    return None


def reviewer_available(agent="agy"):
    table = reviewers()
    return agent in table and find_exe(table[agent]["argv"][0]) is not None


def tail(path, chars):
    if not path.exists():
        return ""
    text = path.read_text(encoding="utf-8", errors="replace")
    return text[-chars:]


def build_prompt(task, body, screenshot_path=None):
    parts = ["# Review request", "", task, ""]
    ctx = tail(CONTEXT_DOC, 20000)
    if ctx:
        parts += ["## Project context and owner directives (docs/COLLAB_CONTEXT.md)", "", ctx, ""]
    log = tail(REVIEW_LOG, LOG_TAIL_CHARS)
    if log:
        parts += ["## Recent review log (docs/REVIEW_LOG.md, newest last)", "", log, ""]
    if screenshot_path:
        parts += ["## Screenshot", "", "Open and look at this image as part of the review: %s" % screenshot_path, ""]
    parts += [body, "",
              "Write like a teammate in a GitHub comment: short, specific, file:line where you can.",
              "No em dashes or en dashes. Last line must be VERDICT: APPROVE or VERDICT: REVISE."]
    return "\n".join(parts)


def ask(prompt, agent="agy", timeout=900):
    """Write the prompt to the temp file and run the reviewer CLI on it.
    Returns (ok, text). ok is False when the CLI is missing or failed."""
    table = reviewers()
    if agent not in table:
        return False, "unknown reviewer %r (known: %s)" % (agent, ", ".join(sorted(table)))
    spec = table[agent]
    exe = find_exe(spec["argv"][0])
    if not exe:
        return False, "reviewer CLI %r not found on PATH" % spec["argv"][0]
    PROMPT_FILE.parent.mkdir(parents=True, exist_ok=True)
    PROMPT_FILE.write_text(prompt, encoding="utf-8")
    rel = PROMPT_FILE.relative_to(ROOT).as_posix()
    instruction = INSTRUCTION.format(path=rel)
    argv = [exe] + [a.replace("{instruction}", instruction) for a in spec["argv"][1:]]
    code, out, err = run(argv, timeout=timeout)
    if code != 0:
        return False, "reviewer exited %d: %s" % (code, (err or out)[-2000:])
    return True, out.strip()


def verdict(text):
    for line in reversed(text.strip().splitlines()):
        line = line.strip().strip("*").strip().upper()
        if line.startswith("VERDICT:"):
            return "REVISE" if "REVISE" in line else "APPROVE"
    return "UNKNOWN"


def log_review(source, title, agent, text):
    stamp = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")
    entry = "\n## %s  %s  (%s via %s)\n\n%s\n" % (stamp, title, source, agent, text.strip())
    REVIEW_LOG.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_LOG.open("a", encoding="utf-8") as f:
        f.write(entry)


def git_diff(base=None):
    """Working-tree diff against base (default HEAD), untracked text files included."""
    args = ["git", "diff", base or "HEAD"]
    _, diff, _ = run(args)
    _, untracked, _ = run(["git", "ls-files", "--others", "--exclude-standard"])
    for name in untracked.split():
        p = ROOT / name
        if p.suffix.lower() in SOURCE_EXT and p.is_file() and p.stat().st_size < 200000:
            diff += "\n--- new file %s\n%s\n" % (name, p.read_text(encoding="utf-8", errors="replace"))
    if len(diff) > MAX_DIFF_CHARS:
        diff = diff[:MAX_DIFF_CHARS] + "\n[diff cut at %d chars]\n" % MAX_DIFF_CHARS
    return diff
