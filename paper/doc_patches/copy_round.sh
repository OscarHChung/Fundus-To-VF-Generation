#!/usr/bin/env bash
# Copy a round's patches to the clipboard, ready to paste between the PATCHES brackets.
#   ./paper/doc_patches/copy_round.sh 1
set -euo pipefail
DIR="$(cd "$(dirname "$0")" && pwd)"
F="$DIR/round_${1:?usage: copy_round.sh <round-number>}.json"
[ -f "$F" ] || { echo "no such file: $F" >&2; exit 1; }
python3 - "$F" <<'PY' | pbcopy
import json, sys
p = json.load(open(sys.argv[1], encoding='utf-8'))
if not p:
    sys.exit("patch file is empty")
print(',\n  '.join(json.dumps(x, ensure_ascii=False) for x in p))
sys.stderr.write(f"{len(p)} patch(es) copied to clipboard\n")
PY
