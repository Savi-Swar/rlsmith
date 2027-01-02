#!/bin/sh
# Prepare a Kaggle kernel directory for scripts/kaggle_extract.py (the SNIPS
# slot-filling rehearsal, docs/extract_bench_rehearsal_t4.md) at a pushed
# commit. It does NOT push: get the allocation, log the ledger row in
# ~/Projects/notes/kaggle-gpu-ledger.md, then run the printed command.
#
#   scripts/kaggle_extract_prepare.sh <full-sha> [seed]
set -eu
sha="$1"; seed="${2:-0}"
[ "${#sha}" -eq 40 ] || { echo "give the full 40-character SHA"; exit 2; }
top="$(git rev-parse --show-toplevel)"
git -C "$top" cat-file -e "$sha^{commit}" || { echo "unknown commit $sha"; exit 2; }
git -C "$top" branch -r --contains "$sha" | grep -q . || { echo "$sha is not pushed"; exit 2; }
# the kernel fetches these two files at the same commit
for f in bench/tasks/snips_slots.py scripts/kaggle_json.py; do
  git -C "$top" cat-file -e "$sha:$f" || { echo "$f is not in $sha"; exit 2; }
done
slug="rlsmith-extract-rehearsal"
dir="$HOME/Projects/notes/colab/kaggle-$slug"
mkdir -p "$dir"
git -C "$top" show "$sha:scripts/kaggle_extract.py" \
  | sed -e "s/\"RLSMITH_SHA\", \"__SHA__\"/\"RLSMITH_SHA\", \"$sha\"/" \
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
grep -q "\"RLSMITH_SHA\", \"$sha\"" "$dir/$slug.py" || { echo "the commit was not written into the kernel"; exit 2; }
echo "prepared $dir ($(shasum -a 256 "$dir/$slug.py" | cut -c1-16)...)"
echo "after the allocation and the ledger row: kaggle kernels push -p $dir"
