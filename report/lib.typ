// Helpers of report.typ: look-ups in numbers.json (the outputs of the Kaggle run) and the styling of tables and figures.

#let N = json("numbers.json")
#let S = N.scalar
#let methods = (
  mad: "Robust z-score (MAD)", knn: "kNN distance", lof: "LOF", db: "DBSCAN", iforest: "Isolation Forest", gmm: "GMM",
  svm: "One-Class SVM", pca: "PCA (SPE + T²)", ae: "Autoencoder", svdd: "Deep SVDD",
)
#let nice(name) = (("Robust z-score (MAD)": "Robust z-score", "PCA (SPE + T²)": [PCA (SPE + $T^2$)])).at(name, default: name)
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

// x with d decimals (numbers.json holds full precision, so rounding happens once, here)
#let f(x, d: 2) = {
  let r = calc.round(x, digits: d)
  let s = str(calc.abs(r))
  if d > 0 {
    if not s.contains(".") { s += "." }
    while s.split(".").at(1).len() < d { s += "0" }
  }
  if r < 0 { sym.minus }
  s
}
#let pc(x, d: 0) = [#f(100 * x, d: d)%]
#let int(x) = thousands(x)

// a table of the run, one row of it (by its name), and one value
#let st(name) = N.tables.at(name)
#let val(tab, key, col) = {
  let hit = st(tab).find(r => r.values().at(0) == key)
  assert(hit != none, message: tab + ": no row " + str(key))
  hit.at(col)
}
#let chosen(tab) = st(tab).find(r => r.chosen)
#let main(m, col) = val("main", methods.at(m), col)
#let pr(m) = f(main(m, "PR-AUC"), d: 3)
#let stab(m) = f(val("stability", methods.at(m), "stability"))
#let power(m) = val("power", methods.at(m), "power")
#let caught(m, kind) = val("power_by_kind", methods.at(m), kind)
#let oc(m, s) = val("oc", methods.at(m), s)
#let base = S.test_churners / S.test_users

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

// The one sentence of a section that a reader in a hurry should see.
#let key(body) = block(
  width: 100%, inset: (left: 9pt, y: 6pt, right: 6pt), stroke: (left: 2.5pt + accent), fill: rgb("#eef3f8"), body,
)
#let graph(name, width: 100%) = align(center, image("/figures/" + name + ".svg", width: width))
