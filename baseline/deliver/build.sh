#!/bin/bash
# Phase 0 build: refresh every RESULTS.md, write README + report (MD, HTML, PDF) + slides, and pack the zip.
#   bash baseline/deliver/build.sh            ->  work/deliverables/wsfinal-p0-baseline-<YYYYMMDD>.zip
# Rerun whenever more Kaggle runs land; every number and finding is recomputed from work/baseline/.
set -e
cd "$(dirname "$0")/../.."
OUT=work/deliverables/p0; NODE=work/deliverables/node
SK=$(ls -d ~/.claude/skills/synced/*/pptx 2>/dev/null | head -1)
[ -d $NODE/node_modules/pptxgenjs ] || (mkdir -p $NODE && cd $NODE && npm init -y >/dev/null && npm install -q pptxgenjs marked)
.venv/bin/python -m baseline.deliver.build
node baseline/deliver/render_report.js $NODE $OUT
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=$OUT/REPORT.pdf "file://$PWD/$OUT/REPORT.html" 2>/dev/null
NODE_PATH=$PWD/$NODE/node_modules node baseline/deliver/slides.js $NODE $OUT $SK
uv run -q --no-project --with defusedxml --with lxml --with python-pptx --with Pillow \
  python $SK/scripts/office/validate.py $OUT/slides.pptx | tail -1
# The archive: documents, code, run files and metrics. No MS MARCO / course text, no corpora, no model weights.
NAME=wsfinal-p0-baseline-$(date +%Y%m%d)
STAGE=work/deliverables/$NAME; rm -rf $STAGE && mkdir -p $STAGE/results
cp $OUT/README.md $OUT/REPORT.md $OUT/REPORT.pdf $OUT/slides.pptx $OUT/results.json $STAGE/
rsync -a --exclude __pycache__ --exclude deliver baseline $STAGE/
for d in work/baseline/*/; do
  c=$(basename $d); [ -f $d/eval.json ] || continue
  mkdir -p $STAGE/results/$c && cp $d/eval.json $STAGE/results/$c/ && cp -r $d/runs $STAGE/results/$c/ 2>/dev/null || true
done
find $STAGE/results -name "*.run" -exec gzip -9 {} +    # run files are ~90% of the size; the zip itself stays stored (-0)
[ -d work/baseline/nevir ] && cp -r work/baseline/nevir $STAGE/results/
[ -d work/baseline/latency ] && cp -r work/baseline/latency $STAGE/results/
(cd work/deliverables && rm -f $NAME.zip && zip -q -r -0 $NAME.zip $NAME)
rm -rf $STAGE
ls -lh work/deliverables/$NAME.zip
