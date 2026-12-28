"""Build an offline, single-file review page. Serve only the rendered page on loopback."""
import argparse,json
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder",type=Path)
    p.add_argument("--serve",type=int)
    args=p.parse_args()
    folder=args.folder
    html=folder/'index.html'
    payload=json.loads((folder/'gallery.json').read_bytes())
    template=Path(__file__).with_name('page.html').read_text(encoding='utf-8')
    assert template.count('__EVIDENCE__')==1
    s=template.replace('__EVIDENCE__',json.dumps(payload,separators=(',',':'),allow_nan=False).replace('</',r'<\/'))
    html.write_text(s,encoding='utf-8')
    print(html,html.stat().st_size,flush=True)
    if not args.serve:return
    class Page(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_GET(self,head=False):
            if self.path.split('?')[0] not in ('/','/index.html'):return self.send_error(404)
            data=html.read_bytes()
            self.send_response(200)
            self.send_header('Content-Type','text/html; charset=utf-8')
            self.send_header('Cache-Control','no-store')
            self.send_header('Content-Length',str(len(data)))
            self.end_headers()
            if not head:self.wfile.write(data)
        def do_HEAD(self):self.do_GET(True)
    ThreadingHTTPServer(('127.0.0.1',args.serve),Page).serve_forever()
if __name__=='__main__':main()
