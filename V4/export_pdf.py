from pathlib import Path
import win32com.client
word=win32com.client.DispatchEx('Word.Application')
word.Visible=False
word.DisplayAlerts=0
word.AutomationSecurity=3
try:
    path=Path('paper.docx').resolve()
    doc=word.Documents.Open(str(path),ReadOnly=True,AddToRecentFiles=False,Visible=False)
    try:
        doc.ExportAsFixedFormat(str(path.with_suffix('.pdf')),17)
    finally:
        doc.Close(False)
finally:
    word.Quit()
