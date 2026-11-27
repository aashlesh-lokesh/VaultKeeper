#!/usr/bin/env bash
# MCP Inspector walkthrough (Step 11, D17): propose -> execute -> undo through the Inspector's CLI
# mode, against a DISPOSABLE fixture. Run from anywhere in Git Bash (Windows) or bash (POSIX):
#
#   bash scripts/inspector_walkthrough.sh <new-fixture-dir>
#
# <new-fixture-dir> must NOT exist yet: the script creates it and never deletes anything, so an
# existing folder (the real sandbox, data/, a previous fixture) can never be touched. The fixture gets
# its own root (sandbox/), config (vk.yaml) and database (data/vk.db). Each Inspector call starts a
# fresh server process over stdio, like the Inspector UI does on Connect, so the history checks also
# prove that the log survives restarts.
set -u -o pipefail
INSPECTOR="@modelcontextprotocol/inspector@2.15.0"
ARG="${1:?usage: bash scripts/inspector_walkthrough.sh <new-fixture-dir>}"
REPO="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)" || exit 2
if [ -x "$REPO/.venv/Scripts/vaultkeeper-fileops.exe" ]; then EXE="$REPO/.venv/Scripts/vaultkeeper-fileops.exe"
elif [ -x "$REPO/.venv/bin/vaultkeeper-fileops" ]; then EXE="$REPO/.venv/bin/vaultkeeper-fileops"
else echo "vaultkeeper-fileops is not installed; run 'uv sync' first" >&2; exit 2; fi

if [ -e "$ARG" ] || [ -L "$ARG" ]; then
  echo "refusing to use '$ARG': it already exists; pass a path that does not exist yet" >&2; exit 2
fi
# Parents may already exist; the fixture root itself is created EXCLUSIVELY: plain mkdir fails if
# anything appeared at that path since the check above (no mkdir -p here), so the walkthrough only
# ever uses a directory it created itself.
PARENT="$(dirname -- "$ARG")"
mkdir -p -- "$PARENT" || { echo "cannot create the parent folder '$PARENT'" >&2; exit 2; }
mkdir -- "$ARG" || { echo "refusing to use '$ARG': it could not be created exclusively (it may already exist)" >&2; exit 2; }
FIX="$(cd "$ARG" && pwd)" || exit 2   # resolved ONCE, before any other cd: every later use is absolute
mkdir "$FIX/sandbox" "$FIX/sandbox/Docs" "$FIX/sandbox/Photos" "$FIX/out" || exit 2
printf 'p%.0s' $(seq 1 100) > "$FIX/sandbox/Docs/report.pdf" || exit 2
printf 'hello notes\n' > "$FIX/sandbox/Docs/notes.txt" || exit 2
printf 'jpg' > "$FIX/sandbox/Photos/IMG_1.jpg" || exit 2
printf "allowed_roots:\n  - './sandbox'\ndb_path: './data/vk.db'\n" > "$FIX/vk.yaml" || exit 2
CFG="$(cd "$FIX" && (pwd -W 2>/dev/null || pwd))/vk.yaml"   # a native path for the server on Windows
OUT="$FIX/out"
FAILED=0
fail() { echo "FAIL  $*"; FAILED=1; }

# insp <name> <expect: ok|error:<CODE>> <inspector args...>
insp() {
  local name="$1" expect="$2"; shift 2
  (cd "$FIX" && npx -y "$INSPECTOR" --cli -e "VAULTKEEPER_CONFIG=$CFG" "$EXE" "$@") > "$OUT/$name.json" 2> "$OUT/$name.err"
  local got
  got=$(python - "$OUT/$name.json" <<'PY'
import json, re, sys
try:
    d = json.load(open(sys.argv[1], encoding="utf-8"))
except Exception:
    print("unreadable"); sys.exit()
if "tools" in d:
    print("ok"); sys.exit()
text = " ".join(c.get("text", "") for c in d.get("content", []))
m = re.search(r"Error executing tool \w+: ([A-Z_]+):", text)
print(f"error:{m.group(1)}" if d.get("isError") and m else ("error:?" if d.get("isError") else "ok"))
PY
)
  if [ "$got" = "$expect" ]; then echo "PASS  $name  ($got)"; else fail "$name  expected $expect, got $got"; fi
}
field() { python -c "import json,sys; d=json.load(open(sys.argv[1], encoding='utf-8'))['structuredContent']; print(eval(sys.argv[2], {}, {'d': d}))" "$OUT/$1.json" "$2" 2>/dev/null || echo "<unreadable>"; }
# snap <file>: snapshot of the fixture root; a failed snapshot fails the walkthrough
snap() {
  if ! (cd "$FIX/sandbox" && find . | LC_ALL=C sort) > "$OUT/$1" || [ ! -s "$OUT/$1" ]; then
    fail "snapshot $1 could not be taken"
  fi
}
same() {
  if [ ! -s "$OUT/$1" ] || [ ! -s "$OUT/$2" ]; then fail "$3 (a snapshot is missing)"
  elif cmp -s "$OUT/$1" "$OUT/$2"; then echo "PASS  $3"
  else fail "$3"; fi
}
check() { if [ "$1" = "$2" ]; then echo "PASS  $3 ($1)"; else fail "$3: expected $2, got $1"; fi; }

echo "      fixture=$FIX"
snap tree-0-original.txt
check "$(wc -l < "$OUT/tree-0-original.txt" | tr -d ' ')" "6" "fixture has the expected 6 entries"
insp 01-tools-list         ok --method tools/list
check "$(python -c "import json,sys; print(sorted(t['name'] for t in json.load(open(sys.argv[1]))['tools']))" "$OUT/01-tools-list.json" 2>/dev/null)" \
  "['execute_batch', 'get_file_info', 'list_directory', 'list_history', 'propose_batch', 'read_text_file', 'search_files', 'undo_batch']" "eight tools"
insp 02-list-directory     ok --method tools/call --tool-name list_directory
check "$(field 02-list-directory "[e['name'] for e in d['entries']]")" "['Docs', 'Photos']" "the fixture root, not anything else"
insp 03-history-empty      ok --method tools/call --tool-name list_history
check "$(field 03-history-empty "len(d['batches'])")" "0" "history starts empty"
insp 04-propose-rejected   error:BATCH_REJECTED --method tools/call --tool-name propose_batch \
  --tool-arg 'operations=[{"op":"move","src":"Docs/report.pdf","dst":"../outside"}]'
insp 05-propose            ok --method tools/call --tool-name propose_batch \
  --tool-arg 'operations=[{"op":"mkdir","dst":"Archive"},{"op":"move","src":"Docs/report.pdf","dst":"Archive"}]'
snap tree-1-after-propose.txt
same tree-0-original.txt tree-1-after-propose.txt "the proposal changed no file"
BATCH=$(field 05-propose "d['batch_id']")
echo "      batch_id=$BATCH"
insp 06-undo-too-early     error:BATCH_STATE --method tools/call --tool-name undo_batch --tool-arg "batch_id=$BATCH"
insp 07-execute            ok --method tools/call --tool-name execute_batch --tool-arg "batch_id=$BATCH"
check "$(field 07-execute "d['state']")" "done" "executed"
snap tree-2-after-execute.txt
check "$(grep -c '^./Archive/report.pdf$' "$OUT/tree-2-after-execute.txt")" "1" "report.pdf moved into Archive"
insp 08-execute-again      error:BATCH_STATE --method tools/call --tool-name execute_batch --tool-arg "batch_id=$BATCH"
insp 09-history-done       ok --method tools/call --tool-name list_history --tool-arg limit=5
check "$(field 09-history-done "[(b['batch_id'], b['state']) for b in d['batches']]")" "[('$BATCH', 'done')]" "history after execute"
insp 10-undo-preview       ok --method tools/call --tool-name undo_batch --tool-arg "batch_id=$BATCH" --tool-arg dry_run=true
check "$(field 10-undo-preview "(d['dry_run'], d['state'], d['undone'])")" "(True, 'undone', [2, 1])" "undo preview"
snap tree-3-after-preview.txt
same tree-2-after-execute.txt tree-3-after-preview.txt "the preview changed no file"
insp 11-undo               ok --method tools/call --tool-name undo_batch --tool-arg "batch_id=$BATCH"
check "$(field 11-undo "(d['dry_run'], d['state'], d['undone'], d['skipped'])")" "(False, 'undone', [2, 1], [])" "undo"
snap tree-4-after-undo.txt
same tree-0-original.txt tree-4-after-undo.txt "the original tree is back"
insp 12-history-undone     ok --method tools/call --tool-name list_history
check "$(field 12-history-undone "[(b['batch_id'], b['state']) for b in d['batches']]")" "[('$BATCH', 'undone')]" "final history"
insp 13-path-escape        error:PATH_OUTSIDE_ROOTS --method tools/call --tool-name get_file_info --tool-arg 'path=../../Windows'
insp 14-unknown-argument   error:INVALID_ARGUMENT --method tools/call --tool-name list_history --tool-arg limit=5 --tool-arg force=true
insp 15-unknown-batch      error:BATCH_NOT_FOUND --method tools/call --tool-name execute_batch --tool-arg batch_id=20260101-000000-abcd

if [ "$FAILED" = 0 ]; then echo "ALL CHECKS PASSED (outputs in $OUT)"; else echo "SOME CHECKS FAILED (outputs in $OUT)"; exit 1; fi
