"""agent-review MCP server: stdio JSON-RPC 2.0, Python stdlib only.

Lets Claude Code ask a local reviewer CLI (agy by default, more in
reviewers.json) for a second opinion. No API keys, no extra spend.
Every answer is appended to docs/REVIEW_LOG.md, and the tail of that log goes
into every new review so reviewers remember earlier rounds.
"""
import json
import sys

import common as C

PROTOCOL = "2024-11-05"

TOOLS = [
    {
        "name": "ask_reviewer",
        "description": "Ask the local reviewer CLI a question about the project. Read-only.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "topic": {"type": "string", "description": "Short topic, used as the log title"},
                "question": {"type": "string"},
                "files": {"type": "array", "items": {"type": "string"}, "description": "Repo-relative files to include"},
                "screenshot_path": {"type": "string"},
                "agent": {"type": "string", "description": "Reviewer name from reviewers.json (default agy)"},
            },
            "required": ["topic", "question"],
        },
    },
    {
        "name": "review_milestone",
        "description": "Review the current work (diff against main by default) at a milestone.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "milestone": {"type": "string"},
                "screenshot_path": {"type": "string"},
                "include_diff": {"type": "boolean", "default": True},
                "notes": {"type": "string"},
            },
            "required": ["milestone"],
        },
    },
    {
        "name": "review_pr",
        "description": "Fetch a PR's diff and comments with gh, review it with the local CLI, post the review "
                       "as a PR comment and set reviewer:approved or reviewer:revise.",
        "inputSchema": {
            "type": "object",
            "properties": {
                "pr_number": {"type": "integer"},
                "screenshot_path": {"type": "string"},
                "post_to_github": {"type": "boolean", "default": True},
            },
            "required": ["pr_number"],
        },
    },
    {
        "name": "suggest_ui_and_features",
        "description": "Show the reviewer a screenshot and ask for UI polish and feature ideas.",
        "inputSchema": {
            "type": "object",
            "properties": {"screenshot_path": {"type": "string"}, "focus": {"type": "string"}},
            "required": ["screenshot_path"],
        },
    },
]


def read_files(files):
    out = []
    for name in files or []:
        p = (C.ROOT / name).resolve()
        if C.ROOT not in p.parents or not p.is_file():
            out.append("### %s\n(not found or outside the repo)\n" % name)
            continue
        out.append("### %s\n```\n%s\n```\n" % (name, p.read_text(encoding="utf-8", errors="replace")[:60000]))
    return "\n".join(out)


def ask_reviewer(a):
    agent = a.get("agent") or "agy"
    body = "## Question\n\n%s\n\n%s" % (a["question"], read_files(a.get("files")))
    prompt = C.build_prompt("Topic: %s" % a["topic"], body, a.get("screenshot_path"))
    ok, text = C.ask(prompt, agent)
    if ok:
        C.log_review("ask_reviewer", a["topic"], agent, text)
    return text


def review_milestone(a):
    body = "## Notes\n\n%s\n" % (a.get("notes") or "(none)")
    if a.get("include_diff", True):
        _, base, _ = C.run(["git", "merge-base", "HEAD", "main"])
        _, stat, _ = C.run(["git", "diff", "--stat", base.strip() or "HEAD"])
        body += "\n## Diff stat\n\n```\n%s\n```\n\n## Diff\n\n```diff\n%s\n```\n" % (stat, C.git_diff(base.strip() or None))
    prompt = C.build_prompt("Milestone review: %s. Check correctness, regressions, missing tests and "
                            "whether it follows the owner directives." % a["milestone"], body, a.get("screenshot_path"))
    ok, text = C.ask(prompt)
    if ok:
        C.log_review("review_milestone", a["milestone"], "agy", text)
    return text


def review_pr(a):
    n = str(int(a["pr_number"]))
    code, view, err = C.run(["gh", "pr", "view", n, "--json", "title,body,headRefName,baseRefName,comments,reviews"])
    if code != 0:
        return "gh pr view failed: %s" % err.strip()
    _, diff, _ = C.run(["gh", "pr", "diff", n], timeout=180)
    if len(diff) > C.MAX_DIFF_CHARS:
        diff = diff[:C.MAX_DIFF_CHARS] + "\n[diff cut]\n"
    info = json.loads(view)
    comments = "\n".join("- %s: %s" % (c.get("author", {}).get("login", "?"), c.get("body", "")) for c in info.get("comments", []))
    body = ("## PR #%s: %s (%s -> %s)\n\n%s\n\n## Comments so far (the owner's word is final)\n\n%s\n\n## Diff\n\n```diff\n%s\n```\n"
            % (n, info["title"], info["headRefName"], info["baseRefName"], info.get("body") or "", comments or "(none)", diff))
    prompt = C.build_prompt("Review this pull request like a careful teammate.", body, a.get("screenshot_path"))
    ok, text = C.ask(prompt)
    if not ok:
        return text
    v = C.verdict(text)
    C.log_review("review_pr", "PR #%s %s" % (n, v), "agy", text)
    if a.get("post_to_github", True):
        C.PROMPT_FILE.write_text("Local reviewer (agy):\n\n" + text, encoding="utf-8")
        C.run(["gh", "pr", "comment", n, "--body-file", str(C.PROMPT_FILE)])
        add, rm = ("reviewer:approved", "reviewer:revise") if v == "APPROVE" else ("reviewer:revise", "reviewer:approved")
        C.run(["gh", "pr", "edit", n, "--add-label", add, "--remove-label", rm])
        text += "\n\n(posted to PR #%s, label %s)" % (n, add)
    return text


def suggest_ui_and_features(a):
    body = "## Focus\n\n%s\n" % (a.get("focus") or "anything that would make it nicer to use")
    prompt = C.build_prompt("Look at the screenshot and suggest UI polish and features. Rank by value for effort.",
                            body, a["screenshot_path"])
    ok, text = C.ask(prompt)
    if ok:
        C.log_review("suggest_ui_and_features", a.get("focus") or "ui", "agy", text)
    return text


HANDLERS = {"ask_reviewer": ask_reviewer, "review_milestone": review_milestone,
            "review_pr": review_pr, "suggest_ui_and_features": suggest_ui_and_features}


def reply(id_, result=None, error=None):
    msg = {"jsonrpc": "2.0", "id": id_}
    if error:
        msg["error"] = error
    else:
        msg["result"] = result
    sys.stdout.write(json.dumps(msg) + "\n")
    sys.stdout.flush()


def handle(msg):
    method, id_ = msg.get("method"), msg.get("id")
    if id_ is None:
        return  # notification (notifications/initialized and friends)
    if method == "initialize":
        reply(id_, {"protocolVersion": msg.get("params", {}).get("protocolVersion", PROTOCOL),
                    "capabilities": {"tools": {}},
                    "serverInfo": {"name": "agent-review", "version": "0.1.0"}})
    elif method == "ping":
        reply(id_, {})
    elif method == "tools/list":
        reply(id_, {"tools": TOOLS})
    elif method == "tools/call":
        p = msg.get("params", {})
        fn = HANDLERS.get(p.get("name"))
        if not fn:
            reply(id_, error={"code": -32602, "message": "unknown tool %s" % p.get("name")})
            return
        try:
            text = fn(p.get("arguments") or {})
            reply(id_, {"content": [{"type": "text", "text": text}]})
        except Exception as e:  # report, keep serving
            reply(id_, {"content": [{"type": "text", "text": "error: %r" % e}], "isError": True})
    else:
        reply(id_, error={"code": -32601, "message": "method not found: %s" % method})


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            reply(None, error={"code": -32700, "message": "parse error"})
            continue
        handle(msg)


if __name__ == "__main__":
    main()
