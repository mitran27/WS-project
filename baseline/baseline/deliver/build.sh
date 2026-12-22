#!/bin/bash
# Part I report: refresh every RESULTS.md and write the report (Markdown, HTML, PDF) from the result files.
#   bash baseline/baseline/deliver/build.sh       ->  work/deliverables/p0/REPORT.{md,html,pdf}
# Every number and finding is recomputed from work/baseline/.
set -e
cd "$(dirname "$0")/../../.."
OUT=work/deliverables/p0; NODE=work/deliverables/node
[ -d $NODE/node_modules/marked ] || (mkdir -p $NODE && cd $NODE && npm init -y >/dev/null && npm install -q marked)
PYTHONPATH=inference:training:baseline .venv/bin/python main.py baseline.deliver.build
node baseline/baseline/deliver/render_report.js $NODE $OUT
"/Applications/Google Chrome.app/Contents/MacOS/Google Chrome" --headless=new --disable-gpu --no-pdf-header-footer \
  --print-to-pdf=$OUT/REPORT.pdf "file://$PWD/$OUT/REPORT.html" 2>/dev/null
ls -lh $OUT/REPORT.pdf
