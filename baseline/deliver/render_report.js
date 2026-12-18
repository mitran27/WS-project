// REPORT.md -> REPORT.html (print-styled) ; the PDF is printed from it by headless Chrome (build.sh).
const fs = require("fs"), path = require("path");
const { marked } = require(path.resolve(process.argv[2], "node_modules", "marked"));
const dir = process.argv[3];
const md = fs.readFileSync(path.join(dir, "REPORT.md"), "utf8");
const css = `
@page { size: Letter; margin: 0.8in 0.75in; }
body { font-family: "Charter", "Georgia", serif; font-size: 10.5pt; line-height: 1.45; color: #1b1f24; max-width: 7in; margin: auto; }
h1 { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 20pt; line-height: 1.2; margin: 0 0 6pt; }
h2 { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 14pt; margin: 18pt 0 6pt; }
h3 { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 11.5pt; margin: 14pt 0 4pt; }
h2, h3, h4 { page-break-after: avoid; break-after: avoid; }
h4 { font-family: "Helvetica Neue", Arial, sans-serif; font-size: 10pt; margin: 10pt 0 4pt; color: #444; }
table { border-collapse: collapse; width: 100%; font-size: 8pt; margin: 6pt 0 10pt; page-break-inside: avoid; }
th, td { border-bottom: 0.5pt solid #ccd; padding: 2.5pt 4pt; text-align: left; vertical-align: top; }
th { background: #eef1f5; font-family: "Helvetica Neue", Arial, sans-serif; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #f4f6f9; border-radius: 4pt; }
code { font-family: Menlo, monospace; font-size: 8.5pt; }
img { max-width: 100%; display: block; margin: 6pt auto 2pt; }
pre { background: #f4f6f9; padding: 6pt; font-size: 8pt; white-space: pre-wrap; }
`;
const html = `<!doctype html><html><head><meta charset="utf-8"><title>Project 16 report</title><style>${css}</style></head><body>${marked.parse(md)}</body></html>`;
fs.writeFileSync(path.join(dir, "REPORT.html"), html);
console.log("wrote REPORT.html");
