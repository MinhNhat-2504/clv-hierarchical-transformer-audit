"""Build paper.docx from the JLISS template (jliss_template.docx) and the files in text/.

Markup in text/*.txt:
  #Title        Header 1 (numbered by the template)     #*Title  unnumbered Header 1
  ##Title       Header 2 (numbered by the template)
  =formula|n    display equation with number n          @name    table/figure from tables.py
  Label: text   in an unnumbered section, 'Label:' is set in bold
  anything else: body paragraph
Citations: [@key] parenthetical, adjacent ones are merged; [@!key] narrative.
References: text/refs.txt, one per line as @key|Author et al., Year|APA reference with *italics*.
"""
import re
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

TITLE = ('Does a Hierarchical Transformer Outperform RFM and BG/NBD for Customer Revenue Forecasting? '
         'An Audit under Temporal Evaluation')
AUTHORS = [('Kien Xuan Pham', '1'), ('Nhat Trinh Ngoc Minh', '2'), ('Linh Nguyen Thi My', '2')]
AFFIL = {'1': 'Faculty of Management Information Systems, Ho Chi Minh University of Banking, Ho Chi Minh City, Vietnam',
         '2': 'Faculty of Information Technology, Van Lang School of Technology, Van Lang University, Ho Chi Minh City, Vietnam'}
CORRESP = 'Linh Nguyen Thi My'
EMAILS = ['kienpx@hub.edu.vn', 'nhat.2474802010280@vanlanguni.vn', 'linh.ntm@vlu.edu.vn (Corresponding author)']
KEYWORDS = ('customer lifetime value; customer relationship management; decision support; hierarchical Transformer; '
            'rolling-origin evaluation; data leakage')
TEXT_WIDTH = 16.5  # cm, Letter with 1-inch margins
REF_SIZE = 11
W14 = 'http://schemas.microsoft.com/office/word/2010/wordml'
BLIND = '--blind' in sys.argv   # anonymized copy for double-blind review

d = Document(str(ROOT / 'jliss_template.docx'))
body = d._element.body
P = [deepcopy(p._p) for p in d.paragraphs]
for lang in d.styles.element.iter(qn('w:lang')):      # the template marks body text as British English
    if lang.get(qn('w:val')) == 'en-GB':
        lang.set(qn('w:val'), 'en-US')
title_box = deepcopy(d.paragraphs[0]._p)
for el in list(body):
    if el.tag != qn('w:sectPr'):
        body.remove(el)
for key, rel in list(d.part.rels.items()):
    if rel.reltype in (RT.HYPERLINK, RT.IMAGE):
        d.part.drop_rel(key)
for t in title_box.iter(qn('w:t')):               # editor box: Vol. xx (20xx) ... DOI ...20xx.XXXX
    t.text = {'13': 'xx', '23': 'xx'}.get(t.text, t.text.replace('2023', '20xx'))


def paragraph(i):
    el = deepcopy(P[i])
    for name in ('paraId', 'textId'):               # ids must be unique, Word assigns new ones
        el.attrib.pop(f'{{{W14}}}{name}', None)
    for child in list(el):
        if child.tag != qn('w:pPr'):
            el.remove(child)
    body.insert(len(body) - 1, el)
    return Paragraph(el, d)


def run(p, t, bold=None, italic=None, sup=False, size=None, style=None):
    r = p.add_run(t, style)
    r.bold, r.italic = bold, italic
    if sup:
        r.font.superscript = True
    if size:
        r.font.size = Pt(size)
    return r


def rich(p, t, size=None):
    """Add text with *italic* spans."""
    for k, part in enumerate(re.split(r'\*', t)):
        if part:
            run(p, part, italic=True if k % 2 else None, size=size)


def unnumber(p):
    num = OxmlElement('w:numPr')
    for tag in ('w:ilvl', 'w:numId'):
        e = OxmlElement(tag)
        e.set(qn('w:val'), '0')
        num.append(e)
    p._p.get_or_add_pPr().append(num)
    p.paragraph_format.left_indent = Pt(0)
    p.paragraph_format.first_line_indent = Pt(0)


def front(abstract):
    d.core_properties.title = TITLE
    d.core_properties.author = ', '.join(a for a, _ in AUTHORS)
    d.core_properties.last_modified_by = ''
    d.core_properties.comments = ''
    body.insert(len(body) - 1, title_box)
    p = Paragraph(title_box, d)
    for r in list(title_box.findall(qn('w:r'))):
        if r.find('.//' + qn('w:pict')) is None:
            title_box.remove(r)
    run(p, TITLE)
    if BLIND:                                         # same height as the author block, so both files have the same pages
        p = paragraph(1)
        run(p, '[Author names, affiliations and email addresses removed for blind review]')
        p.paragraph_format.space_after = Pt(90.2)
        return abstract_block(abstract)
    p = paragraph(1)
    for k, (name, aff) in enumerate(AUTHORS):
        run(p, (', ' if k else '') + name + ' ')
        run(p, aff + ('*' if name == CORRESP else ''), sup=True)
    for k, (key, text) in enumerate(AFFIL.items()):
        p = paragraph(2 if k == 0 else 3)
        run(p, key, sup=True)
        run(p, ' ' + text)
    run(paragraph(4), ', '.join(EMAILS))
    abstract_block(abstract)


def abstract_block(abstract):
    p = paragraph(5)
    run(p, 'Abstract.', style='abstract head Char')
    run(p, ' ' + abstract)
    p = paragraph(6)
    run(p, 'Keywords:', style='keyword head Char')
    run(p, ' ' + KEYWORDS)


def clean_app_properties():
    """docProps/app.xml of the template holds a company name, the template title and a read-only flag."""
    for part in d.part.package.iter_parts():
        if str(part.partname) == '/docProps/app.xml':
            part._blob = ('<?xml version="1.0" encoding="UTF-8" standalone="yes"?>\n<Properties xmlns="http://schemas.openxml'
                          'formats.org/officeDocument/2006/extended-properties"><Application>Microsoft Office Word</Application>'
                          '</Properties>').encode()


def text(t, first):
    p = paragraph(9 if first else 15)
    if first:
        p.paragraph_format.widow_control = True      # at least two lines below a heading
    rich(p, t)
    return p


def labelled(t):
    p = paragraph(9)
    label, rest = t.split(': ', 1)
    run(p, label + ':', bold=True)
    rich(p, ' ' + rest)
    p.paragraph_format.space_after = Pt(3)


def figure_paragraph():
    """'Figure' style of the template. Its afterLines="100" (12 pt) would override any space_after."""
    p = paragraph(21)
    p._p.pPr.find(qn('w:spacing')).set(qn('w:afterLines'), '0')
    return p


def caption(t, table=True):
    p = figure_paragraph()
    p.alignment = A.CENTER
    label, rest = (t.split('. ', 1) if table else t.split(': ', 1))
    run(p, label + ('.' if table else ':'), bold=True, size=10)
    run(p, ' ' + rest, size=10)
    p.paragraph_format.space_before = Pt(8 if table else 3)
    p.paragraph_format.space_after = Pt(3 if table else 10)
    p.paragraph_format.keep_with_next = table
    return p


def border(cell, sides, sz=8):
    tcPr = cell._tc.get_or_add_tcPr()
    b = tcPr.find(qn('w:tcBorders'))
    if b is None:
        b = OxmlElement('w:tcBorders')
        tcPr.append(b)
    for side in sides:
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:val'), 'single')
        e.set(qn('w:sz'), str(sz))
        e.set(qn('w:color'), '000000')
        b.append(e)


def table(cap, rows, widths, size=10):
    caption(cap)
    tab = d.add_table(rows=0, cols=len(widths))
    tab.alignment = WD_TABLE_ALIGNMENT.CENTER
    tab.autofit = False
    widths = [w * TEXT_WIDTH / sum(widths) for w in widths]
    pr = tab._tbl.tblPr
    tw = OxmlElement('w:tblW')
    tw.set(qn('w:w'), str(int(TEXT_WIDTH * 567)))
    tw.set(qn('w:type'), 'dxa')
    for old in pr.findall(qn('w:tblW')):
        pr.remove(old)
    pr.find(qn('w:jc')).addprevious(tw)             # schema order: tblW, jc, tblLayout, tblCellMar, tblLook
    mar = OxmlElement('w:tblCellMar')
    for side in ('left', 'right'):
        e = OxmlElement(f'w:{side}')
        e.set(qn('w:w'), '57')
        e.set(qn('w:type'), 'dxa')
        mar.append(e)
    pr.find(qn('w:tblLook')).addprevious(mar)
    for c, w in zip(tab.columns, widths):
        c.width = Cm(w)
    n = len(rows)
    for j, row in enumerate(rows):
        tr = tab.add_row()
        if j == 0:
            tr._tr.get_or_add_trPr().append(OxmlElement('w:tblHeader'))
        for cell, value, w in zip(tr.cells, row, widths):
            cell.width = Cm(w)
            p = cell.paragraphs[0]
            p.alignment = A.CENTER
            f = p.paragraph_format
            f.keep_with_next = j < n - 1
            f.space_before = Pt(0.5)
            f.space_after = Pt(0.5)
            f.first_line_indent = Pt(0)
            f.left_indent = Pt(0)
            f.line_spacing = 1.0
            value = str(value)
            bold = value.startswith('**') or j == 0
            if value:
                run(p, value.lstrip('*'), bold=bold or None, size=size)
            mark = OxmlElement('w:rPr')
            sz = OxmlElement('w:sz')
            sz.set(qn('w:val'), str(int(size * 2)))
            mark.append(sz)
            p._p.get_or_add_pPr().append(mark)
            if j == 0:
                border(cell, ['top', 'bottom'])
            if j == n - 1:
                border(cell, ['bottom'])
    p = d.add_paragraph()
    body.remove(p._p)
    body.insert(len(body) - 1, p._p)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.line_spacing = Pt(6)


def figure(path, cap, width=15.5):
    p = figure_paragraph()
    p.alignment = A.CENTER
    p.paragraph_format.keep_with_next = True
    p.paragraph_format.space_after = Pt(2)
    p.paragraph_format.line_spacing = 1.0
    p.paragraph_format.space_before = Pt(6)
    p.add_run().add_picture(str(path), width=Cm(width))
    caption(cap, table=False)


def math_run(t):
    """One run of an equation. Word sets letters in italics unless the style is plain."""
    r = OxmlElement('m:r')
    if t in ('Loss', 'BCE', 'Gini', 'log', 'exp', 'Σ'):
        pr, sty = OxmlElement('m:rPr'), OxmlElement('m:sty')
        sty.set(qn('m:val'), 'p')
        pr.append(sty)
        r.append(pr)
    e = OxmlElement('m:t')
    e.set(qn('xml:space'), 'preserve')
    e.text = t
    r.append(e)
    return r


def hat(t):
    acc, e = OxmlElement('m:acc'), OxmlElement('m:e')
    e.append(math_run(t))
    acc.append(e)
    return acc


def equation(t, n):
    tab = d.add_table(rows=1, cols=2)
    tab.autofit = False
    for k, w in enumerate([TEXT_WIDTH - 1.5, 1.5]):
        tab.columns[k].width = Cm(w)
        tab.cell(0, k).width = Cm(w)
        p = tab.cell(0, k).paragraphs[0]
        p.alignment = A.CENTER if k == 0 else A.RIGHT
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        if k:
            run(p, f'({n})')
        else:
            math = OxmlElement('m:oMath')
            for part in filter(None, re.split(r'(Loss|BCE|Gini|log|exp|Σ|ŷ)', t)):
                math.append(hat('y') if part == 'ŷ' else math_run(part))
            p._p.append(math)


def reference(t):
    t = re.sub(r'"([^"]+)"', '“\\1”', t)
    p = paragraph(15)
    p.alignment = A.LEFT
    f = p.paragraph_format
    f.left_indent = Cm(1.27)
    f.first_line_indent = Cm(-1.27)
    f.space_after = Pt(1.5)
    url = re.search(r'(https?://\S+)$', t)
    rich(p, t[:url.start()] if url else t, size=REF_SIZE)
    if url:
        link = OxmlElement('w:hyperlink')
        link.set(qn('r:id'), d.part.relate_to(url.group(1), RT.HYPERLINK, is_external=True))
        link.append(run(p, url.group(1), size=REF_SIZE)._r)
        p._p.append(link)


def cite(raw, refs):
    label = {k: v[0] for k, v in refs.items()}

    def narrative(k):
        who, year = label[k].rsplit(', ', 1)
        return f"{who.replace(' & ', ' and ')} ({year})"

    def group(m):
        keys = re.findall(r'\[@(!?)([\w-]+)\]', m.group(0))
        if len(keys) == 1 and keys[0][0] == '!':
            return narrative(keys[0][1])
        assert not any(bang for bang, _ in keys), m.group(0)
        items = sorted((label[k].rsplit(', ', 1) for _, k in keys), key=lambda x: (x[0].lower(), x[1]))
        out = []
        for who, year in items:
            if out and out[-1][0] == who:
                out[-1][1].append(year)
            else:
                out.append((who, [year]))
        return '(' + '; '.join(f"{who}, {', '.join(years)}" for who, years in out) + ')'

    return re.sub(r'\[@!?[\w-]+\](?:, \[@!?[\w-]+\])*', group, raw)


def nobreak(t):
    """Non-breaking spaces inside [low, high], in 'p < .001' and in 'Table 5'."""
    t = re.sub(r"(?<!\w)'(\w+)'", '“\\1”', t).replace("'", '’')      # curly quotes and apostrophes
    t = re.sub(r'\[([−+]?[\d,.]+), ([−+]?[\d,.]+)\]', '[\\1,\u00a0\\2]', t)
    t = re.sub(r' ∈ \{[^}]*\}', lambda m: m.group(0).replace(' ', '\u00a0'), t)      # a set such as {3, 4, 5} stays on one line
    t = t.replace('log(1 + ', 'log(1\u00a0+\u00a0')
    t = re.sub(r'\bp ([<=]) (\.\d+)', 'p\u00a0\\1\u00a0\\2', t)
    return re.sub(r'\b(Tables?|Fig\.|Sections?) (\d)', '\\1\u00a0\\2', t)


def build():
    import tables
    raw = '\n'.join((ROOT / 'text' / n).read_text(encoding='utf-8-sig') for n in ('paper_front.txt', 'paper_results.txt', 'paper_back.txt'))
    refs = {}
    for line in (ROOT / 'text' / 'refs.txt').read_text(encoding='utf-8-sig').splitlines():
        if line.startswith('@'):
            key, lab, ref = line[1:].split('|', 2)
            refs[key] = (lab, ref)
    used = set(k for _, k in re.findall(r'\[@(!?)([\w-]+)\]', raw))
    missing = used - set(refs)
    assert not missing, missing
    unused = set(refs) - used
    assert not unused, unused
    raw = nobreak(cite(raw, refs))
    if BLIND:
        raw = raw.replace('https://github.com/MinhNhat-2504/clv-hierarchical-transformer-audit',
                          '[repository link removed for blind review]')
        raw = re.sub(r'^Author contributions: .*$', 'Author contributions: [removed for blind review]', raw, flags=re.M)
    assert '[@' not in raw
    front((ROOT / 'text' / 'abstract.txt').read_text(encoding='utf-8-sig').strip())
    first = True
    plain = False
    for t in raw.splitlines():
        t = t.rstrip()
        if not t or t.startswith('%'):
            continue
        if t.startswith('##'):
            p = paragraph(11)
            run(p, t[2:])
            p.paragraph_format.keep_with_next = True
            first = True
        elif t.startswith('#'):
            p = paragraph(8)
            plain = t.startswith('#*')
            if plain:
                unnumber(p)
            run(p, t[2:] if plain else t[1:])
            p.paragraph_format.keep_with_next = True
            first = True
        elif t.startswith('='):
            f, n = t[1:].rsplit('|', 1)
            equation(f, n)
        elif t.startswith('@'):
            getattr(tables, t[1:])(table, figure, None)
            first = True
        elif plain and re.match(r'^[A-Z][\w ]{2,30}: ', t):
            labelled(t)
        else:
            text(t, first or t[0].islower())        # 'where ...' after an equation continues the sentence
            first = False
    p = paragraph(8)
    unnumber(p)
    run(p, 'References')
    for key in sorted(refs, key=lambda k: refs[k][1].lower().replace(' ', '')):
        reference(refs[key][1])
    clean_app_properties()
    if BLIND:
        d.core_properties.author = ''
        (ROOT / 'submission').mkdir(exist_ok=True)
        d.save(str(ROOT / 'submission' / 'paper_blind.docx'))
    else:
        d.save(str(ROOT / 'paper.docx'))


if __name__ == '__main__':
    build()
