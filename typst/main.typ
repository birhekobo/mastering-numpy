#import "macros.typ": chapter-template, code-block, admonition, exercise-block, quiz-question, formula-block

#set document(title: "Mastering NumPy: A Practical Guide to Numerical Computing with Python")
#set page(numbering: "1", margin: (top: 2.5cm, bottom: 2.5cm, left: 2.5cm, right: 2.5cm))
#set text(font: ("Libertinus Serif", "Times New Roman"), size: 11pt, lang: "en")

#show heading.where(level: 1): it => {
  pagebreak()
  v(3em)
  text(size: 28pt, weight: "bold", fill: navy, it)
  v(1.5em)
}

#align(center, text(size: 36pt, weight: "bold", fill: navy)[
  Mastering NumPy
])

#align(center, text(size: 18pt)[
  *A Practical Guide to Numerical Computing with Python*
])

#v(1cm)
#align(center, text(size: 12pt)[Birhanu Asmerom])

#v(2cm)
#align(center, text(size: 11pt, fill: gray)[
  *NumPy* is the fundamental package for scientific computing in Python. \
  This book covers everything from basic array operations to advanced \
  remote sensing and machine learning applications.
])

#pagebreak()

#outline()

#pagebreak()

= Introduction to NumPy
#include "chapters/chapter01.typ"

= NumPy Array Basics
#include "chapters/chapter02.typ"

= Array Creation Techniques
#include "chapters/chapter03.typ"

= Indexing and Slicing
#include "chapters/chapter04.typ"

= Universal Functions and Broadcasting
#include "chapters/chapter05.typ"

= Statistical Analysis with NumPy
#include "chapters/chapter06.typ"

= Linear Algebra with NumPy
#include "chapters/chapter07.typ"

= Random Number Generation
#include "chapters/chapter08.typ"

= Reshaping, Combining, and Splitting
#include "chapters/chapter09.typ"

= Performance and Vectorization
#include "chapters/chapter10.typ"

= Remote Sensing and Geospatial Arrays
#include "chapters/chapter11.typ"

= NumPy for Machine Learning
#include "chapters/chapter12.typ"

= Visualization with NumPy and Matplotlib
#include "chapters/chapter13.typ"

= NumPy in the Ecosystem
#include "chapters/chapter14.typ"

= Capstone Project
#include "chapters/chapter15.typ"

#pagebreak()
= Bibliography
#bibliography("bibliography.bib", title: none)
