import json
from pathlib import Path
root=Path(__file__).resolve().parent
data=json.loads((root/'supervised_map_data.json').read_text())
fragment=(root/'book_map_fragment.template.html').read_text().replace('BOOK_DATA_PLACEHOLDER',json.dumps(data,ensure_ascii=False,separators=(',',':')).replace('</','<\\/'))
(root/'book-map-fragment.html').write_text(fragment)
shell=(root/'standalone_shell.template.html').read_text()
(root/'book-embedding-map.html').write_text(shell.replace('BOOK_FRAGMENT_PLACEHOLDER',fragment))
print('Created standalone view and inline source')
