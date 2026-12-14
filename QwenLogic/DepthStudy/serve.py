"""Local-only live demo. No labels, uploads or persistent remote service."""
from pathlib import Path
import sys,json,subprocess,threading,webbrowser,argparse
from http.server import BaseHTTPRequestHandler,HTTPServer
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE.parent))
from predict import validate
from remote_config import remote_command
def query(req):
    item=validate(req)
    seed=req.get('seed')
    if type(seed)!=int or seed not in (42,43,44) or req.get('model') not in ('joint','loops'):raise ValueError('请选择模型和种子')
    host,base=remote_command(depth=True)
    cmd=base+' --seed '+str(seed)+(' --joint' if req['model']=='joint' else '')
    proc=subprocess.run(['ssh','-o','BatchMode=yes','-o','ConnectTimeout=8',host,cmd],input=json.dumps(item).encode(),capture_output=True,timeout=100)
    if proc.returncode:raise RuntimeError('本次未得到推理结果，请核对 SSH 连接、模型文件与 GPU 可用性。')
    return dict(item,**json.loads(proc.stdout),example_id='自定义题目')
class App(BaseHTTPRequestHandler):
    def respond(self,value,kind='application/json',code=200):
        body=value if isinstance(value,bytes) else json.dumps(value,ensure_ascii=False).encode()
        self.send_response(code)
        for h,v in [('Content-Length',str(len(body))),('Content-Type',kind+'; charset=utf-8'),('X-Frame-Options','DENY'),('Cache-Control','no-store')]:self.send_header(h,v)
        self.end_headers();self.wfile.write(body)
    def do_GET(self):
        if self.path!='/':return self.send_error(404)
        self.respond((HERE/'lab.html').read_bytes(),'text/html')
    def do_POST(self):
        host='127.0.0.1:'+str(self.server.server_port)
        if self.path!='/infer' or self.headers.get('Host')!=host or self.headers.get('Origin')!='http://'+host:return self.send_error(403)
        try:
            n=int(self.headers.get('Content-Length','0'))
            if not 0<n<18000 or self.headers.get_content_type()!='application/json':raise ValueError('仅接受单题 JSON 输入')
            self.respond(query(json.loads(self.rfile.read(n))))
        except (RuntimeError,TypeError,ValueError) as e:self.respond({'error':str(e)},code=400)
        except Exception:self.respond({'error':'无法访问推理服务，或已超时。'},code=503)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('--open',action='store_true');p.add_argument('--port',type=int,default=8774)
    args=p.parse_args()
    with HTTPServer(('127.0.0.1',args.port),App) as srv:
        url=f'http://127.0.0.1:{srv.server_port}/';print(url,flush=True)
        if args.open:threading.Timer(.4,lambda:webbrowser.open(url)).start()
        srv.serve_forever()
