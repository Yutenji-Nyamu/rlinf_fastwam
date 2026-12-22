from pathlib import Path
import sys,json
h=Path(__file__).resolve().parent
if sys.argv[1]=='check':
    import pack152
    assert len(json.loads((h/'match152.json').read_bytes()))==50
    print('matching expert instructions enabled')
