"""Export Word files to PDF. Usage: export_pdf.py [file.docx ...], default paper.docx."""
import sys
from pathlib import Path
import win32com.client
word=win32com.client.DispatchEx('Word.Application')
if word.Documents.Count:                 # not a new session, so leave it alone
    raise SystemExit('Word has open documents in this session. Close Word and run this again.')
word.Visible=False
word.DisplayAlerts=0
word.AutomationSecurity=3
try:
    for name in sys.argv[1:] or ['paper.docx']:
        path=Path(name).resolve()
        doc=word.Documents.Open(str(path),ReadOnly=True,AddToRecentFiles=False,Visible=False)
        try:
            doc.ExportAsFixedFormat(str(path.with_suffix('.pdf')),17)
        finally:
            doc.Close(False)
finally:
    word.Quit()
