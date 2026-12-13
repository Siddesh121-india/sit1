ABL-1 and ABL-2 Reports -- Compilation Instructions
=====================================================
Project: Kannada-English Code-Mixed Sentiment Analysis Using NLP
Siddaganga Institute of Technology, Tumakuru

CONTENTS
--------
  ABL1_Report.tex        ABL-1 report source (12 pages)
  ABL2_Report.tex        ABL-2 report source (12 pages)
  preamble.tex           Shared SIT formatting (cover, header, styles)
  references.bib         Verified bibliography (12 genuine references)
  abl1/graphics/         ABL-1 figures (performance graphs)
  abl1/images/           ABL-1 screenshots
  abl2/graphics/         ABL-2 figures (performance graphs)
  abl2/images/           ABL-2 screenshots (genuine app captures)
  evidence/              Source evidence (screenshots, graphs, results)

HOW TO COMPILE (pdfLaTeX)
-------------------------
1. Install a LaTeX distribution (TeX Live / MiKTeX / MacTeX) with these
   packages: geometry, fancyhdr, titlesec, booktabs, longtable, caption,
   subcaption, enumitem, amsmath, algorithmicx (algpseudocode), tikz,
   tcolorbox, listings, hyperref, setspace, lmodern.
   On Debian/Ubuntu:
     sudo apt-get install texlive-latex-base texlive-latex-recommended \
         texlive-latex-extra texlive-science texlive-fonts-recommended

2. Compile ABL-1 (run pdfLaTeX twice for TOC / cross-references):
     pdflatex ABL1_Report.tex
     pdflatex ABL1_Report.tex

3. Compile ABL-2:
     pdflatex ABL2_Report.tex
     pdflatex ABL2_Report.tex

4. (Optional) Combine into a single 24-page PDF:
     pdfunite ABL1_Report.pdf ABL2_Report.pdf Complete_ABL_Report.pdf

5. On Overleaf: upload this folder (or the ZIP), set the compiler to
   pdfLaTeX, and open ABL1_Report.tex / ABL2_Report.tex.

NOTES
-----
* Page size is US Letter (612 x 792 bp), matching the reference template.
* Each report is exactly 12 pages; the combined report is 24 pages.
* The official SIT logo (SIT_Logo.png, included in this folder) is embedded
  on both cover pages via preamble.tex. NOTE: Evalora_Template.zip was not
  present in the workspace at build time (searched all folders/branches);
  if you add it, its original preamble.tex/borders can replace the recreated
  SIT-style layout in preamble.tex while keeping the same content.
* Subject code is set to 21AD745 -- please verify against college records /
  the reference template and update in preamble.tex if required.
* All screenshots are genuine captures of the running Streamlit application
  (Playwright). All metrics are measured from executed runs (see evidence/).
* Kannada script is shown inside screenshots/graphs only; the LaTeX body uses
  transliteration because pdfLaTeX does not render Devanagari/Kannada Unicode.
