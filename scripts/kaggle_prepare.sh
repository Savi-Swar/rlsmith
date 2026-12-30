#!/bin/sh
# Prepare a Kaggle kernel directory for scripts/kaggle_json.py at a pushed
# commit. It does NOT push: log the ledger row in
# ~/Projects/notes/kaggle-gpu-ledger.md first, then run the printed command.
#
#   scripts/kaggle_prepare.sh <rehearsal|scored|seeds|mathcode|math|code> <full-sha> [seed]
#   (seeds mode runs the seeds in SETTINGS["seeds"]; the seed argument is
#   only the check part's)
set -eu
mode="$1"; sha="$2"; seed="${3:-0}"
case "$mode" in rehearsal|scored|seeds|mathcode|math|code) ;; *) echo "mode: rehearsal, scored, seeds, mathcode, math or code"; exit 2 ;; esac
[ "${#sha}" -eq 40 ] || { echo "give the full 40-character SHA"; exit 2; }
top="$(git rev-parse --show-toplevel)"
git -C "$top" cat-file -e "$sha^{commit}" || { echo "unknown commit $sha"; exit 2; }
git -C "$top" branch -r --contains "$sha" | grep -q . || { echo "$sha is not pushed"; exit 2; }
case "$mode" in
  mathcode) slug="rlsmith-mathcode-rehearsal" ;;
  math|code) slug="rlsmith-$mode-scored" ;;
  *) slug="rlsmith-json-$mode" ;;
esac
dir="$HOME/Projects/notes/colab/kaggle-$slug"
mkdir -p "$dir"
git -C "$top" show "$sha:scripts/kaggle_json.py" \
  | sed -e "s/__SHA__/$sha/" -e "s/__MODE__/$mode/" \
        -e "s/os.environ.get(\"RLSMITH_SEED\", \"0\")/os.environ.get(\"RLSMITH_SEED\", \"$seed\")/" \
  > "$dir/$slug.py"
cat > "$dir/kernel-metadata.json" <<META
{
  "id": "saviturswarup1/$slug",
  "title": "$slug",
  "code_file": "$slug.py",
  "language": "python",
  "kernel_type": "script",
  "is_private": true,
  "enable_gpu": true,
  "enable_tpu": false,
  "enable_internet": true,
  "keywords": ["gpu"],
  "dataset_sources": [],
  "kernel_sources": [],
  "competition_sources": [],
  "model_sources": [],
  "machine_shape": "NvidiaTeslaT4"
}
META
python3 -I -c "import ast,sys; ast.parse(open(sys.argv[1]).read())" "$dir/$slug.py"
grep -c "$sha" "$dir/$slug.py" >/dev/null
echo "prepared $dir ($(shasum -a 256 "$dir/$slug.py" | cut -c1-16)...)"
echo "after the ledger row is logged: kaggle kernels push -p $dir"
