// Helpers of report.typ: look-ups in numbers.json (the outputs of the Kaggle run) and the styling of tables and figures.

#let N = json("numbers.json")
#let S = N.scalar
#let methods = (
  mad: "Robust z-score (MAD)", lof: "LOF", db: "DBSCAN", iforest: "Isolation Forest", gmm: "GMM",
  svm: "One-Class SVM", pca: "PCA (SPE)", ae: "Autoencoder", svdd: "Deep SVDD",
)
#let accent = rgb("#1f4e79")

// ---- numbers -------------------------------------------------------------------------------------------------------

#let thousands(n) = {
  let s = str(calc.round(n))
  let out = ""
  for (i, c) in s.clusters().enumerate() {
    if i > 0 and calc.rem(s.len() - i, 3) == 0 { out += "," }
    out += c
  }
  out
}

// x with d decimals. A value that lies exactly on a rounding boundary may already have been rounded once in
// part4_stats.md: with 3 decimals it is rounded as in the notebook (N.halves), otherwise it is marked with metadata and
// the build script lists it for a manual check.
#let f(x, d: 3) = {
  let r = calc.round(x, digits: d)
  let s = str(calc.abs(r))
  if d > 0 {
    if not s.contains(".") { s += "." }
    while s.split(".").at(1).len() < d { s += "0" }
  }
  let scaled = calc.abs(x) * calc.pow(10, d)
  let half = str(calc.abs(x))
  if d == 3 and half in N.halves { s = N.halves.at(half) }
  else if calc.abs(scaled - calc.floor(scaled) - 0.5) < 1e-7 { [#metadata(str(x) + " -> " + s)<ambiguous>] }
  if r < 0 { sym.minus }
  s
}
#let pc(x, d: 0) = [#f(100 * x, d: d)%]
#let int(x) = thousands(x)

// one row of a table (by the name in its first column), and one value of it
#let row(tab, key) = {
  let hit = tab.rows.find(r => r.values().at(0) == key)
  assert(hit != none, message: "no row " + key)
  hit
}
#let val(tab, key, col) = row(tab, key).at(col)
#let st(name) = N.stats.at(name)

#let main(m, col) = val(N.main, methods.at(m), col)
#let beh(m, col) = val(N.behaviour, methods.at(m), col)
#let pr(m) = f(main(m, "PR-AUC"))
#let roc(m) = f(main(m, "ROC-AUC"))
#let p1(m) = f(main(m, "precision@1%"), d: 2)
#let sil(m) = f(main(m, "silhouette (flagged vs normal)"), d: 2)
#let secs(m) = { let t = main(m, "runtime_s"); if t < 10 { f(t, d: 1) } else { f(t, d: 0) } }
#let bpr(m) = f(beh(m, "PR-AUC"))
#let broc(m) = f(beh(m, "ROC-AUC"))
#let base = S.test_churners / S.test_users
#let lift(m) = f(main(m, "PR-AUC") / base, d: 1)
#let ci(m) = {
  let r = row(st("Bootstrap 95% intervals (test)"), methods.at(m))
  [#f(r.at("PR-AUC 2.5%"))–#f(r.at("PR-AUC 97.5%"))]
}
#let inj(m, kind) = f(val(st("Injected: ROC-AUC"), methods.at(m), kind), d: 2)
#let caught(m, kind) = pc(val(st("Injected: caught"), methods.at(m), kind))

// validation PR-AUC of one hyperparameter setting: grid("search_lof", (n_neighbors: 1600))
#let setting(name, params) = {
  let hits = st(name).rows.filter(r => params.pairs().all(((k, v)) => r.at(k) == v))
  assert(hits.len() == 1, message: name + ": " + str(hits.len()) + " settings match")
  hits.at(0)
}
#let grid-pr(name, ..params) = f(setting(name, params.named()).at("val PR-AUC"))
#let grid-range(name) = {
  let v = st(name).rows.map(r => r.at("val PR-AUC"))
  [#f(calc.min(..v))–#f(calc.max(..v))]
}

// minimum–maximum of one column over the nine methods
#let span(tab, col, d: 3) = {
  let v = methods.values().map(m => val(tab, m, col))
  [#f(calc.min(..v), d: d)–#f(calc.max(..v), d: d)]
}

// ---- tables and figures --------------------------------------------------------------------------------------------

#let head(..cells) = table.header(..cells.pos().map(c => table.cell(fill: accent, text(fill: white, weight: "bold", c))))
#let tbl(columns: auto, align: left, size: 8.2pt, inset: (x: 5pt, y: 3.2pt), caption: none, label: none, ..cells) = [
  #figure(
    kind: table, caption: caption,
    {
      set text(size: size)
      set par(justify: false, leading: 0.5em)
      table(
        columns: columns, align: align, inset: inset, stroke: (x, y) => (bottom: 0.4pt + luma(200)),
        ..cells,
      )
    },
  ) #label
]

// A figure of the notebook, or the part of it between the fractions l–r (horizontal) and t–b (vertical).
#let part(name, l: 0, r: 1, t: 0, b: 1) = layout(size => {
  let path = "/figures/" + name + ".png"
  let whole = measure(image(path))
  let w = size.width / (r - l)
  let h = w * (whole.height / whole.width)
  box(width: size.width, height: h * (b - t), clip: true, place(dx: -l * w, dy: -t * h, image(path, width: w, alt: name)))
})

// Background from white (share 0) to the accent colour (share 1), and the text colour that is readable on it.
#let shade(share) = color.mix((white, 100% - share * 100%), (accent, share * 100%), space: rgb)
#let ink(share) = if share > 0.76 { white } else { black }

// Light-to-dark cell for a value between lo and hi.
#let heat(x, lo, hi, d: 2) = {
  let share = calc.clamp((x - lo) / (hi - lo), 0, 1)
  table.cell(fill: shade(share), align: center, text(fill: ink(share), f(x, d: d)))
}

#let takeaway(body) = block(
  width: 100%, inset: (left: 9pt, y: 5pt, right: 6pt), stroke: (left: 2.5pt + accent), fill: rgb("#eef3f8"), body,
)
