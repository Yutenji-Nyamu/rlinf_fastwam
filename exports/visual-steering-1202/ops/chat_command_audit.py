"""Count finished shell calls in a single Codex chat. Emit only aggregate statistics."""
import argparse
from collections import Counter, defaultdict
from datetime import datetime
import json
from pathlib import Path
import re


ANSI = re.compile(r"\x1b(?:\[[\d;?]*[a-zA-Z]|\][^\x07]*\x07)")
TRACEBACK = "Traceback (most recent call last):"
EMPTY_READ = re.compile(r"(?i)\b(Get-Content|Get-ChildItem|Get-NetTCPConnection|Get-Command|Get-Process|Select-String)\b")
LAST_RG = re.compile(r"(?im)(?:^|[;\n|])\s*(?:&\s+)?rg(?:\.exe)?\s+")
QUOTED = re.compile(r"'(?:[^']|'')*'|\"(?:(?:`.)|[^\"`])*\"")
PS_MARKER = re.compile(r"(?im)^(?:Get-Content|Get-ChildItem|Get-Item|Set-Location|Select-String|Resolve-Path)\s*:")
PS_MISSING = re.compile(r"(?i)cannot find path|could not find a part of the path|does not exist|PathNotFound|找不到路径|不存在")
GIT_TRUST = re.compile(r"(?im)^fatal: detected dubious ownership")
PARSE = re.compile(r"(?im)^ParserError\s*:|^SyntaxError\s*:|^At line:\d+ char:\d+|Unexpected token .* in expression|Missing closing .* in expression|Variable reference is not valid")
FILE_ERR = {"FileNotFoundError", "NotADirectoryError"}
CODEC_ERR = {"UnicodeDecodeError", "UnicodeEncodeError", "JSONDecodeError"}
NETWORK_ERR = {"AuthenticationException", "SSHException", "ConnectionResetError", "ProxyError", "ConnectionRefusedError", "TimeoutError", "ConnectionAbortedError"}


def classify(command, output, exit_code):
    shell = QUOTED.sub("ARG", command)
    rg_lines = "\n".join(line for line in output.splitlines() if line.startswith("rg:"))
    os_codes = set(re.findall(r"os error (\d+)", rg_lines))
    if "123" in os_codes:
        return "windows_path_syntax"
    if "5" in os_codes:
        return "search_access"
    if os_codes & {"2", "3"} or PS_MARKER.search(output) and PS_MISSING.search(output):
        return "missing_path"
    if GIT_TRUST.search(output):
        return "git_ownership"
    if re.search(r"(?im)^ConvertFrom-Json\s*:", output):
        return "encoding_or_json"
    if PARSE.search(output):
        return "shell_syntax"
    if TRACEBACK in output:
        trace = output.rsplit(TRACEBACK, 1)[-1]
        exceptions = re.findall(r"(?m)^([a-zA-Z_.]*(?:Error|Exception))(?::|$)", trace)
        exc = exceptions[-1].split(".")[-1] if exceptions else ""
        if exc in CODEC_ERR or exc == "LookupError" and "encoding" in trace.lower():
            return "encoding_or_json"
        if exc in FILE_ERR:
            return "missing_path"
        if exc in NETWORK_ERR:
            return "network_or_login"
        return "script_or_test"
    if (re.search(r"(?im)^(?:ssh: |fatal: unable to access |curl: \(\d+\))",output)
            or re.search(r"(?im)^(?:.*: )?(?:Connection timed out|Connection refused|Authentication failed)\s*$",output)):
        return "network_or_login"
    if rg_lines or re.search(r"(?im)^.+?: (?:the term |a parameter cannot|cannot bind|cannot validate argument)|^usage:|^CommandNotFoundException|^InvalidOperation:|^Select-String:|^Get-Content:|^Get-Item:",output):
        return "command_arguments"
    if re.search(r"(?im)^fatal: |^error: failed to push |^git: ",output):
        return "other_git"
    if not output.strip() and exit_code == 1:
        matches = list(LAST_RG.finditer(shell))
        if matches:
            tail = shell[matches[-1].end():]
            if not re.search(r"[;\n]\s*\S", tail.strip()) and all(re.match(r"\s*Select-Object\b",part,re.I) for part in tail.split("|")[1:]):
                return "empty_search"
        if EMPTY_READ.search(shell):
            return "empty_lookup"
        return "other_no_diagnostic"
    if exit_code == -1:
        return "interrupted_or_no_exit"
    last_statement = re.split(r"[;\n]", shell.strip())[-1]
    if EMPTY_READ.search(last_statement) and re.search(r"(?i)-ErrorAction\s+SilentlyContinue",last_statement):
        return "optional_lookup_silent"
    if LAST_RG.search(shell) or EMPTY_READ.search(shell):
        return "mixed_lookup_unresolved"
    return "other_no_diagnostic"


def collect(path, cutoff):
    kinds, outcomes, workdays = Counter(), Counter(), defaultdict(set)
    failed_commands, days = Counter(), Counter()
    found = set()
    signatures = Counter()
    wrapper_failures = Counter()
    failed_wrappers = set()
    first = last = None
    with path.open("rb") as stream:
        for line in stream:
            is_command = b'"CommandExecution"' in line[:1500] and b'"item_completed"' in line[:600]
            is_wrapper = b'"custom_tool_call_output"' in line[:400]
            if not is_command and not is_wrapper:
                continue
            record = json.loads(line)
            stamp = datetime.fromisoformat(record["timestamp"].replace("Z", "+00:00"))
            if stamp > cutoff:
                continue
            payload = record.get("payload", {})
            if is_wrapper and record["type"] == "response_item" and payload.get("type") == "custom_tool_call_output":
                output = payload.get("output", "")
                if isinstance(output, list):
                    output = " ".join(v["text"] for v in output if isinstance(v, dict) and isinstance(v.get("text"), str))
                call_id = payload.get("call_id")
                if isinstance(output, str) and output.lower().startswith(("script failed", "script threw")) and call_id not in failed_wrappers:
                    failed_wrappers.add(call_id)
                    wrapper_failures[wrapper_reason(output.lower())] += 1
                continue
            item = payload.get("item", {})
            if record["type"] != "event_msg" or payload.get("type") != "item_completed" or item.get("type") != "CommandExecution":
                continue
            if item["id"] in found or item.get("exit_code") is None:
                continue
            found.add(item["id"])
            first = stamp.isoformat() if not first else first
            last = stamp.isoformat()
            code = item["exit_code"]
            outcomes[str(code)] += 1
            if code == 0:
                continue
            cmd = item["command"]
            cmd = cmd[-1] if isinstance(cmd, list) else cmd
            output = ANSI.sub("",item.get("aggregated_output") or "").replace("\r","")
            kind = classify(cmd, output, code)
            kinds[kind] += 1
            day = stamp.astimezone(cutoff.tzinfo).date().isoformat()
            days[day] += 1
            workdays[kind].add(day)
            failed_commands[cmd] += 1
            if kind == "windows_path_syntax" and any(("*" in line or "?" in line) for line in output.splitlines() if line.startswith("rg:") and "os error 123" in line):
                signatures["glob_in_invalid_path"] += 1
    failed = sum(kinds.values())
    assert failed + outcomes["0"] == len(found)
    return {"until": cutoff.isoformat(), "first_command":first, "last_command":last,
            "shell_commands":len(found), "nonzero":failed, "exit_codes":dict(outcomes),
            "reasons":{k:{"count":v,"days":len(workdays[k])} for k,v in kinds.most_common()},
            "special_signatures":dict(signatures),
            "identical_command_groups_with_repeats":sum(v>1 for v in failed_commands.values()),
            "additional_identical_nonzero_exits":sum(v-1 for v in failed_commands.values()),
            "separate_wrapper_errors":dict(wrapper_failures.most_common()),
            "nonzero_by_day":dict(sorted(days.items()))}


def wrapper_reason(output):
    if "use a source or command file" in output:
        return "long_line_guard"
    if "apply_patch" in output:
        if "failed to find expected" in output:
            return "patch_context"
        return "patch_format" if "invalid patch" in output else "other_patch"
    if "syntaxerror" in output:
        return "js_syntax"
    if "typeerror" in output:
        return "js_type"
    return "approval" if "rejected" in output else "other"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("chat_jsonl", type=Path)
    parser.add_argument("--until", required=True, type=datetime.fromisoformat)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    if args.until.tzinfo is None:
        parser.error("--until requires a timezone")
    text = json.dumps(collect(args.chat_jsonl, args.until), indent=2, ensure_ascii=False)
    if args.output:
        args.output.write_text(text+"\n", encoding="utf-8")
    else:
        print(text)
