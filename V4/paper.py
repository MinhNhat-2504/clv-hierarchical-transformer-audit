"""Build paper.docx from the official JADS template (official.docx) and text/paper.txt.

Markup in text/paper.txt:
  #Title            Heading 1 (numbered by the template)      ##Title  Heading 2 (numbered here)
  =formula|n        display equation with number n             @name    table/figure from tables.py
  [n] reference ... https://...                                 anything else: body paragraph
"""
import sys
from copy import deepcopy
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / '.deps'))
from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH as A
from docx.opc.constants import RELATIONSHIP_TYPE as RT
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt
from docx.text.paragraph import Paragraph
from lxml import etree

TITLE = 'Does a hierarchical Transformer outperform RFM and BG/NBD for customer revenue forecasting? An audit under temporal evaluation'
AUTHORS = [('Kien Xuan Pham', '1'), ('Nhat Trinh Ngoc Minh', '2'), ('Linh Nguyen Thi My', '2')]
AFFIL = {'1': 'Faculty of Management Information Systems, Ho Chi Minh University of Banking, Ho Chi Minh City, Vietnam',
         '2': 'Faculty of Information Technology, Van Lang School of Technology, Van Lang University, Ho Chi Minh City, Vietnam'}
CORRESP = ('Linh Nguyen Thi My', 'linh.ntm@vlu.edu.vn')
KEYWORDS = 'Customer lifetime value, Hierarchical Transformer, BG/NBD, Temporal evaluation, Data leakage'

d = Document(str(ROOT / 'official.docx'))
body = d._element.body
P = d.paragraphs
STYLE_IX = {p.style.name: i for i, p in reversed(list(enumerate(P)))}
STYLE_IX.update({'table head': 56, 'table footnote': 57, 'figure caption': 60})
border = deepcopy(d.tables[1]._tbl.tblPr.find(qn('w:tblBorders')))
for el in list(body):
    if el.tag != qn('w:sectPr'):
        body.remove(el)
for key, rel in list(d.part.rels.items()):
    if rel.reltype in (RT.HYPERLINK, RT.IMAGE, RT.COMMENTS):
        d.part.drop_rel(key)
    elif rel.reltype == RT.FOOTNOTES:
        xml = etree.fromstring(rel.target_part.blob)
        nodes = list(xml.iter(qn('w:t')))
        for i, txt in {2: CORRESP[0] + ' ', 4: CORRESP[1], 7: 'DOI: [to be assigned]', 8: ''}.items():
            nodes[i].text = txt
        rel.target_part._blob = etree.tostring(xml, encoding='UTF-8', xml_declaration=True, standalone=True)
for header in (d.sections[0].header, d.sections[0].first_page_header):
    nodes = header._element.xpath('.//w:t')
    for i, txt in enumerate(['Vol. ', '—', ', No. ', '—', ', ', '—', '', ', pp.', ' ', '—', ''], 1):
        if i < len(nodes) - 2:
            nodes[i].text = txt


def paragraph(i):
    el = deepcopy(P[i]._p)
    el.attrib.clear()
    body.insert(len(body) - 1, el)
    p = Paragraph(el, d)
    p.clear()
    return p


def run(p, t, i, j=0):
    r = p.add_run(t)
    prop = P[i].runs[j]._r.rPr if P[i].runs else None
    if prop is not None:
        r._r.insert(0, deepcopy(prop))
    return r


def sup(p, t, i=1, j=0):
    r = run(p, t, i, j)
    r.font.superscript = True
    return r


def front(abstract):
    d.core_properties.title = TITLE
    d.core_properties.author = ', '.join(a for a, _ in AUTHORS)
    d.core_properties.last_modified_by = ''
    run(paragraph(0), TITLE, 0, 2)
    p = paragraph(1)
    for k, (name, aff) in enumerate(AUTHORS):
        run(p, (', ' if k else '') + name, 1)
        if name == CORRESP[0]:
            sup(p, aff + ',')
            ref = deepcopy(P[1].runs[1]._r)                      # footnote reference -> custom '*'
            ref.find('.//' + qn('w:footnoteReference')).set(qn('w:customMarkFollows'), '1')
            p._p.append(ref)
            sup(p, '*')
        else:
            sup(p, aff)
    for k, (key, text) in enumerate(AFFIL.items()):
        p = paragraph(2 + k)
        sup(p, key, 2 + k, 1 if k == 0 else 0)
        run(p, text, 2 + k, 2 if k == 0 else 1)
    run(paragraph(4), '(Received: —   Revised: —   Accepted: —   Available online: —)', 4)
    run(paragraph(5), 'Abstract', 5)
    p = paragraph(6)
    r = p.add_run(abstract)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(9)
    p = paragraph(7)
    run(p, 'Keywords: ', 7)
    run(p, KEYWORDS, 7, 1)


def caption(t, i):
    p = paragraph(i)
    label, rest = t.split('. ', 1)
    run(p, label + '.', i)
    run(p, ' ' + rest, i, 2)
    p.paragraph_format.keep_with_next = i == STYLE_IX['table head']
    return p


def add(t, note=False):
    p = paragraph(STYLE_IX['table footnote'] if note else 9)
    r = p.add_run(t)
    r.font.name = 'Times New Roman'
    r.font.size = Pt(9 if note else 11)
    if note:
        p.alignment = A.LEFT
    return p


def table(cap, rows, widths, note=None, size=10):
    caption(cap, STYLE_IX['table head'])
    tab = d.add_table(rows=0, cols=len(widths))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    tab._tbl.tblPr.insert(2, deepcopy(border))
    widths = [w * 18.1 / sum(widths) for w in widths]
    for c, w in zip(tab.columns, widths):
        c.width = Cm(w)
    for j, row in enumerate(rows):
        tr = tab.add_row()
        if j == 0:
            tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for cell, value, w in zip(tr.cells, row, widths):
            cell.width = Cm(w)
            p = cell.paragraphs[0]
            p.style = 'table copy' if j else 'table col head'
            f = p.paragraph_format
            f.keep_with_next = j < len(rows) - 1
            f.space_before = Pt(1)
            f.space_after = Pt(1.5)
            r = p.add_run(str(value))
            r.font.name = 'Times New Roman'
            r.font.size = Pt(size)
    if note:
        add(note, note=True)
    else:
        p = d.add_paragraph()
        p.paragraph_format.line_spacing = Pt(3)
        p.paragraph_format.space_after = Pt(0)


def figure(path, cap, width=15.5):
    p = paragraph(STYLE_IX['figure'])
    p.alignment = A.CENTER
    p.paragraph_format.keep_with_next = True
    p.add_run().add_picture(str(path), width=Cm(width))
    caption(cap, STYLE_IX['figure caption']).alignment = A.CENTER


def equation(t, n):
    tab = d.add_table(rows=1, cols=2)
    tab.autofit = False
    for k, w in enumerate([16.65, 1.45]):
        tab.columns[k].width = Cm(w)
        tab.cell(0, k).width = Cm(w)
        p = tab.cell(0, k).paragraphs[0]
        p.alignment = A.CENTER
        p.paragraph_format.space_after = Pt(4)
        if k:
            r = p.add_run(f'({n})')
            r.font.name = 'Times New Roman'
            r.font.size = Pt(11)
        else:
            math = OxmlElement('m:oMath')
            mr = OxmlElement('m:r')
            mt = OxmlElement('m:t')
            mt.text = t
            mr.append(mt)
            math.append(mr)
            p._p.append(math)


def ref(t):
    p = paragraph(118)
    p.alignment = A.LEFT
    txt, url = t.split('] ', 1)[1].rsplit(' http', 1)
    run(p, txt + ' [Online]. Available: ', 118)
    url = 'http' + url
    link = OxmlElement('w:hyperlink')
    link.set(qn('r:id'), d.part.relate_to(url, RT.HYPERLINK, is_external=True))
    link.append(run(p, url, 118)._r)
    p._p.append(link)
    p.paragraph_format.keep_together = True


def build():
    import tables
    import re
    raw = '\n'.join((ROOT / 'text' / n).read_text(encoding='utf-8-sig') for n in ('paper_front.txt', 'paper_results.txt', 'paper_back.txt'))
    refs = dict(l[1:].split(' ', 1) for l in (ROOT / 'text' / 'refs.txt').read_text(encoding='utf-8-sig').splitlines() if l.startswith('@'))
    order = []
    for k in re.findall(r'\[@([\w-]+)\]', raw):
        if k not in order:
            order.append(k)
    missing = [k for k in order if k not in refs]
    assert not missing, missing
    unused = [k for k in refs if k not in order]
    if unused:
        print('unused references:', unused)
    raw = re.sub(r'\[@([\w-]+)\]', lambda m: f'[{order.index(m.group(1)) + 1}]', raw)
    text = raw.splitlines() + ['#References'] + [f'[{i + 1}] ' + refs[k] for i, k in enumerate(order)]
    front((ROOT / 'text' / 'abstract.txt').read_text(encoding='utf-8-sig').strip())
    sec = sub = 0
    for t in text:
        t = t.rstrip()
        if not t or t.startswith('%'):
            continue
        if t.startswith('##'):
            sub += 1
            p = paragraph(11)
            p._p.pPr.remove(p._p.pPr.numPr)
            p.paragraph_format.left_indent = Pt(0)
            p.paragraph_format.first_line_indent = Pt(0)
            run(p, f'{sec}.{sub}. ' + t[2:], 11)
        elif t == '#References':
            run(paragraph(STYLE_IX['Heading 5']), 'References', STYLE_IX['Heading 5'])
        elif t.startswith('#'):
            sec += 1
            sub = 0
            p = paragraph(8)
            run(p, t[1:], 8)
            p.paragraph_format.keep_with_next = True
        elif t.startswith('='):
            f, n = t[1:].rsplit('|', 1)
            equation(f, n)
        elif t.startswith('@'):
            getattr(tables, t[1:])(table, figure, add)
        elif t.startswith('[') and t[1].isdigit():
            ref(t)
        else:
            add(t)
    d.save(str(ROOT / 'paper.docx'))


if __name__ == '__main__':
    build()
