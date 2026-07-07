#let chapter-template(title, module-number) = {
  set page(numbering: "1")
  set text(font: ("Libertinus Serif", "Times New Roman"), size: 11pt)
  show heading.where(level: 1): it => {
    v(2em)
    text(size: 24pt, weight: "bold", fill: navy, it)
    v(1em)
  }
  show heading.where(level: 2): it => {
    v(1.5em)
    text(size: 18pt, weight: "bold", fill: rgb("#2c3e50"), it)
    v(0.5em)
  }
  show heading.where(level: 3): it => {
    v(1em)
    text(size: 14pt, weight: "bold", fill: rgb("#34495e"), it)
    v(0.3em)
  }
}

#let code-block(body) = block(
  fill: rgb("#f8f8f8"),
  inset: 8pt,
  radius: 4pt,
  stroke: 0.5pt + rgb("#ddd"),
  body
)

#let admonition(title, body) = block(
  fill: rgb("#eaf2f8"),
  inset: 10pt,
  radius: 4pt,
  stroke: left + 3pt + rgb("#2980b9"),
  [*#title* +#body]
)

#let exercise-block(number, body) = block(
  fill: rgb("#fef9e7"),
  inset: 8pt,
  radius: 4pt,
  stroke: 0.5pt + rgb("#f39c12"),
  [*Exercise #number* +#body]
)

#let quiz-question(number, question, answer) = {
  [*#number.* #question]
  v(0.2em)
  [#text(fill: green, size: 10pt)[*Answer: #answer*]]
  v(0.5em)
}

#let formula-block(body) = block(
  align(center, body)
)
