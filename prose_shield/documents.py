"""Convert local manuscripts to the shared feature schema."""
from pathlib import Path
import re
from .rhythm_features import ROLES, NARRATIVE, split_sentences


def role(title, default="Introduction"):
    title = title.lower()
    for pattern, name in ((r"abstract|summary","Abstract"),(r"method|material|experimental","Methods"),
                          (r"discussion","Discussion"),(r"result|finding","Results"),(r"conclu","Conclusion"),
                          (r"intro|background","Introduction")):
        if re.search(pattern,title):
            return name
    return default


def read_document(path, discipline):
    path = Path(path)
    ext = path.suffix.lower()
    sections, abstract = [], []
    counts = dict(n_main_tables=0,n_main_figs=0,n_si_elements=0,n_si_text_mentions=0)

    def section(title):
        sections.append(dict(sec_idx=len(sections),canonical_role=role(title),raw_title=title,paragraphs=[]))

    def paragraph(text):
        if text.strip():
            if not sections:
                section("Introduction")
            target = abstract if sections[-1]["canonical_role"]=="Abstract" else sections[-1]["paragraphs"]
            target.append(text.strip())

    if ext==".xml":
        from lxml import etree
        root = etree.parse(str(path),etree.XMLParser(resolve_entities=False,load_dtd=False,no_network=True))
        for el in root.xpath("//*"):
            if isinstance(el.tag,str):
                el.tag = etree.QName(el).localname
        counts.update(n_main_tables=len(root.findall(".//body//table-wrap")),n_main_figs=len(root.findall(".//body//fig")))
        section("Abstract")
        for p in root.xpath("//article-meta/abstract//p | //article-meta/abstract[not(.//p)]"):
            paragraph("".join(p.itertext()))
        section("Introduction")
        for node in root.xpath("//body//sec/title | //body//p[not(ancestor::fig or ancestor::table-wrap or ancestor::ref-list)]"):
            (section if node.tag=="title" else paragraph)("".join(node.itertext()))
    elif ext==".docx":
        from docx import Document
        doc = Document(path)
        counts["n_main_tables"] = len(doc.tables)
        for p in doc.paragraphs:
            if p.style.name.startswith("Heading") or p.text.strip().title() in ROLES:
                section(p.text)
            else:
                paragraph(p.text)
    elif ext in (".md",".txt",".tex"):
        text = path.read_text(encoding="utf-8-sig")
        if ext==".tex":
            text = re.sub(r"(?s)^.*?\\begin\{document\}", "",text)
            text = re.sub(r"\\(?:sub)*section\*?\{([^{}]+)\}",r"\n# \1\n",text)
            text = text.replace(r"\begin{abstract}","\n# Abstract\n").replace(r"\end{abstract}","\n# Introduction\n")
            text = re.sub(r"\\(?:cite\w*|label|ref)\{[^{}]*\}|(?<!\\)%[^\n]*", "",text)
            text = re.sub(r"\\[a-zA-Z]+\*?(?:\{([^{}]*)\})?",r"\1",text)
        lines = []
        for line in [*text.splitlines(),""]:
            heading = line.startswith("#") or line.strip().rstrip(":").title() in ROLES
            if heading or not line.strip():
                paragraph(" ".join(lines))
                lines.clear()
                if heading:
                    section(line.strip("# :"))
            else:
                lines.append(line.strip())
    else:
        raise ValueError(f"Unsupported manuscript format {ext}")
    return dict(paper_id=path.name,doi="",pmcid="",source_api="file",discipline=discipline,tier="",journal_code="",
                era="",pub_year=0,pub_date="",abstract_paragraphs=abstract,sections=[s for s in sections if s["paragraphs"]],
                meta_counts=counts)


def paragraphs(doc):
    for i,p in enumerate(doc["abstract_paragraphs"]):
        yield "Abstract",i+1,p
    for section in doc["sections"]:
        for i,p in enumerate(section["paragraphs"]):
            yield section["canonical_role"],i+1,p


def narrative_sentences(doc):
    items = list(paragraphs(doc))
    return [(role,i,s) for role in NARRATIVE for r,i,p in items if role==r for s in split_sentences(p)]
