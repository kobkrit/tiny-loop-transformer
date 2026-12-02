#!/bin/bash
# Downloads the two outside inputs into work/ (not tracked by git):
#   TinyStories (first train shard + validation) for lm.py, and SmolLM2-135M for retrofit.py.
# run.py (arrows and memory tasks) needs nothing: its data is generated on the fly.
set -e
cd "$(dirname "$0")"; mkdir -p work/data work/smol
TS=https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/data
curl -fL -o work/data/ts_train0.parquet $TS/train-00000-of-00004-2d5a1467fff1081b.parquet
curl -fL -o work/data/ts_val.parquet    $TS/validation-00000-of-00001-869c898b519ad725.parquet
for f in config.json tokenizer.json tokenizer_config.json special_tokens_map.json model.safetensors; do
  curl -fL -o work/smol/$f https://huggingface.co/HuggingFaceTB/SmolLM2-135M/resolve/main/$f
done
echo "Now run: cd experiments && python prep_lm.py"
