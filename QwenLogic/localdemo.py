"""Local viewer, manual live questions go only to the configured SSH alias."""
from pathlib import Path
import subprocess,json,threading,webbrowser,argparse
from http.server import HTTPServer,BaseHTTPRequestHandler
from make_demo import compact
from predict import validate
ROOT=Path(__file__).resolve().parent
from remote_config import remote_command
def ask(q):
    row=validate(q)
    host,cmd=remote_command()
    p=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,cmd],
        input=json.dumps(row,ensure_ascii=False).encode(),capture_output=True,timeout=115)
    if p.returncode:
        raise RuntimeError('无法调用 5090。请检查 SSH 连接与 GPU 可用性。')
    ans=json.loads(p.stdout)[0]
    return dict(row,**compact(ans['views'],ans['pooled']),example_id='自定义',ms=ans['ms'],device=ans['device'])
class App(BaseHTTPRequestHandler):
    def send_data(self,obj,code=200,kind='application/json'):
        b=obj if isinstance(obj,bytes) else json.dumps(obj,ensure_ascii=False).encode()
        self.send_response(code)
        self.send_header('Content-Type',kind+'; charset=utf-8')
        self.send_header('Content-Length',str(len(b)))
        self.send_header('Cache-Control','no-store')
        self.send_header('X-Frame-Options','DENY')
        self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.send_data((ROOT/'viewer.html').read_bytes(),kind='text/html')
    def do_POST(self):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.path!='/infer' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host:return self.send_error(403)
        try:
            length=int(self.headers.get('Content-Length','0'))
            if not 0<length<=18000 or self.headers.get_content_type()!='application/json':raise ValueError('输入格式错误')
            self.send_data(ask(json.loads(self.rfile.read(length))))
        except (ValueError,RuntimeError,TypeError) as e:self.send_data(dict(error=str(e)),400)
        except Exception:self.send_data(dict(error='服务器暂不可用，或等待推理超时。'),503)
def main():
    p=argparse.ArgumentParser()
    p.add_argument('--open',action='store_true');p.add_argument('--port',type=int,default=8772)
    a=p.parse_args()
    with HTTPServer(('127.0.0.1',a.port),App) as srv:
        url=f'http://127.0.0.1:{srv.server_port}/'
        print(url,flush=True)
        if a.open:threading.Timer(.4,lambda:webbrowser.open(url)).start()
        srv.serve_forever()
if __name__=='__main__':main()
