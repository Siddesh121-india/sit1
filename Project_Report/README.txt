ABL-1 and ABL-2 Reports -- Compilation Instructions
=====================================================
Project: Kannada-English Code-Mixed Sentiment Analysis Using NLP
Siddaganga Institute of Technology, Tumakuru

CONTENTS
--------
  ABL1_Report.tex        ABL-1 report source (12 pages)
  ABL2_Report.tex        ABL-2 report source (12 pages)
  preamble.tex           ABL-1 Evalora-template formatting (reportpage/TextLine/Image, Times)
  preamble_abl2.tex      Legacy ABL-2 formatting (retained; ABL-2 now also uses preamble.tex)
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
* ABL-1 uses the Evalora template format: preamble.tex defines
  reportpage / \TextLine / \Image fixed-position pages, borders are in
  abl1/graphics/page01.tex..page12.tex and template images are
  abl1/images/img01.png..img06.png (img03 = SIT logo, img06 = diagram).
  ABL-2 uses the same template format: abl2/graphics/page01.tex..page12.tex
  borders and abl2/images/img01.png..img11.png (strips, SIT logo, 8 output
  figures), compiled against the same preamble.tex.
* The official SIT logo (SIT_Logo.png, included in this folder) is embedded
  on both cover pages. Subject: Natural Language Processing (S7CII01), as
  on the template cover page. NOTE: the original Evalora_Template.zip
  (its preamble.tex/border graphics) was not present in the workspace, so
  preamble.tex and the pageXX border files recreate that interface;
  if you add the ZIP, its files can replace them keeping the same content.
* All screenshots are genuine captures of the running Streamlit application
  (Playwright). All metrics are measured from executed runs (see evidence/).
* Kannada script is shown inside screenshots/graphs only; the LaTeX body uses
  transliteration because pdfLaTeX does not render Devanagari/Kannada Unicode.
