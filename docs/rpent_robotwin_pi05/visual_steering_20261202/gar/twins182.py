"""Serve only files in the public gallery manifest on localhost, with MP4 seeking."""
from pathlib import Path
from http.server import ThreadingHTTPServer,BaseHTTPRequestHandler
import sys,re,mimetypes
root=Path(sys.argv[1]).resolve()
allowed=r'/(?:steps\.html|report\.html|index.html|task-[1-4]\.json|video/[1-4]-(?:marked|clean|left|right)\.mp4|source/[1-4]-[01]\.npz)'
class Handler(BaseHTTPRequestHandler):
    def log_message(self,*args):pass
    def do_HEAD(self):self.do_GET(True)
    def do_GET(self,head=False):
        x=self.path.split('?')[0]
        if x=='/':x='/index.html' if (root/'index.html').is_file() else '/report.html'
        if not re.fullmatch(allowed.replace('index.html','index\\.html'),x):return self.send_error(404)
        p=(root/x[1:]).resolve()
        if not p.is_relative_to(root)or not p.is_file():return self.send_error(404)
        size=p.stat().st_size
        span=re.fullmatch(r'bytes=(\d+)-(\d*)',self.headers.get('Range',''))
        a,b=(int(span[1]),min(int(span[2]or size-1),size-1))if span else(0,size-1)
        if a>b:return self.send_error(416)
        self.send_response(206 if span else 200)
        self.send_header('Content-type',mimetypes.guess_type(p.name)[0]or 'application/octet-stream')
        self.send_header('Accept-Ranges','bytes')
        if span:self.send_header('Content-Range',f'bytes {a}-{b}/{size}')
        self.send_header('Content-Length',str(b-a+1));self.end_headers()
        if not head:
            try:
                with p.open('rb')as f:
                    f.seek(a)
                    while a<=b:
                        chunk=f.read(min(2**17,b-a+1))
                        if not chunk:break
                        self.wfile.write(chunk);a+=len(chunk)
            except ConnectionError:pass
ThreadingHTTPServer(('127.0.0.1',9183),Handler).serve_forever()
