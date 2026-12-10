import json, re, sys
import pymupdf

PDF = sys.argv[1] if len(sys.argv) > 1 else "Project_Report/ABL_II_Project_Report_Siddesh_VM.pdf"
doc = pymupdf.open(PDF)

def roman(n):
    vals = [(10,"X"),(9,"IX"),(5,"V"),(4,"IV"),(1,"I")]; out = ""
    for v, s in vals:
        while n >= v: out += s; n -= v
    return out

# collect spans: (page1based, size, text)
spans = []
for pi, page in enumerate(doc, 1):
    d = page.get_text("dict")
    for b in d["blocks"]:
        for ln in b.get("lines", []):
            for sp in ln.get("spans", []):
                spans.append((pi, round(sp["size"], 1), sp["text"].strip()))

def find(text, min_size, exact=False):
    hits = []
    for pi, sz, tx in spans:
        if sz < min_size: continue
        if (tx == text) if exact else (text in tx):
            hits.append(pi)
    return hits

def first_page(text, min_size):
    h = find(text, min_size)
    return h[0] if h else None

pages = {}
# preliminary (16pt headings)
pages["abstract"] = first_page("ABSTRACT", 15)
pages["lof"] = first_page("LIST OF FIGURES", 15)
pages["lot"] = first_page("LIST OF TABLES", 15)
pages["loa"] = first_page("LIST OF ABBREVIATIONS", 15)
# chapters (16pt "CHAPTER N")
ch = {}
for n in range(1, 8):
    p = first_page(f"CHAPTER {n}", 15)
    ch[n] = p; pages[f"ch{n}"] = p
for key, txt in [("refs", "REFERENCES"), ("appA", "APPENDIX A"), ("appB", "APPENDIX B"),
                 ("appC", "APPENDIX C"), ("bib", "BIBLIOGRAPHY")]:
    pages[key] = first_page(txt, 15)
# subsections (14pt "N.M  Title") — search "N.M" prefix in large spans
sec_re = re.compile(r"^(\d+)\.(\d+)\s")
seen = {}
for pi, sz, tx in spans:
    if sz < 13: continue
    m = sec_re.match(tx)
    if m:
        key = f"s{m.group(1)}_{m.group(2)}"
        if key not in seen:
            seen[key] = pi
pages.update(seen)
# figures/tables captions are 11pt; TOC/LoF/LoT entries are also 11pt now —
# distinguish by taking the LAST occurrence page (list pages come first,
# body captions later; captions appear once in body).
def last_page(prefix):
    hits = [pi for pi, sz, tx in spans if tx.startswith(prefix)]
    return hits[-1] if hits else None

figmap = {"fig4_1": "Figure 4.1:", "fig4_2": "Figure 4.2:", "fig4_3": "Figure 4.3:",
          "fig4_4": "Figure 4.4:", "fig4_5": "Figure 4.5:", "fig5_1": "Figure 5.1:",
          "fig5_2": "Figure 5.2:", "fig6_1": "Figure 6.1:", "fig6_2": "Figure 6.2:",
          "fig6_3": "Figure 6.3:", "figC_1": "Figure C.1:", "figC_2": "Figure C.2:"}
for k, pre in figmap.items():
    pages[k] = last_page(pre)
tabmap = {"tab2_1": "Table 2.1:", "tab4_1": "Table 4.1:", "tab4_2": "Table 4.2:",
          "tab4_3": "Table 4.3:", "tab5_1": "Table 5.1:", "tab5_2": "Table 5.2:",
          "tab5_3": "Table 5.3:", "tab6_1": "Table 6.1:", "tab6_2": "Table 6.2:",
          "tab6_3": "Table 6.3:", "tab6_4": "Table 6.4:", "tab6_5": "Table 6.5:",
          "tabB_1": "Table 6.6:"}
for k, pre in tabmap.items():
    pages[k] = last_page(pre)

abs_page, ch1_page = pages["abstract"], pages["ch1"]
out = {}
for k, p in pages.items():
    if p is None:
        print("MISSING", k); continue
    if p < ch1_page:
        out[k] = roman(p - abs_page + 1) if abs_page else str(p)
    else:
        out[k] = str(p - ch1_page + 1)
print(json.dumps(out, indent=0)[:800])
json.dump(out, open("Project_Report/toc_pages.json", "w"), indent=1)
print("abstract pdfpage", abs_page, "ch1 pdfpage", ch1_page, "total pdf pages", doc.page_count)
