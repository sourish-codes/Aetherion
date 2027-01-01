"""Local control surface; all kernels are fixed and input sizes bounded."""
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path
import json
import os
import shutil
from urllib.parse import urlsplit
from native import Native
from benchmark import LABS,run,device_info

ROOT=Path(__file__).resolve().parents[1]
NATIVE=None
STARTUP_ERROR=None
REPORT=ROOT/"reports/v1-measurements.json"
LATEST=ROOT/"runtime/latest.json"
HISTORY=ROOT/"runtime/history.json"

def history():
    if not HISTORY.exists(): return []
    try:
        data=json.loads(HISTORY.read_text(encoding="utf-8"))
        return data if isinstance(data,list) else []
    except (ValueError,OSError): return []

def save_run(result):
    HISTORY.parent.mkdir(exist_ok=True)
    rows=(history()+[result])[-100:]
    temp=HISTORY.with_suffix(".tmp")
    temp.write_text(json.dumps(rows,indent=2,allow_nan=False),encoding="utf-8")
    temp.replace(HISTORY)
    LATEST.write_text(json.dumps(result,indent=2,allow_nan=False),encoding="utf-8")

def current_report():
    base=json.loads(REPORT.read_text(encoding="utf-8")) if REPORT.exists() else {"experiments":[]}
    by_lab={row["lab"]:row for row in base["experiments"]}
    for row in history(): by_lab[row["lab"]]=row
    return {"device":device_info(),"experiments":list(by_lab.values())}

STATIC={"/":("index.html","text/html; charset=utf-8"),"/app.js":("app.js","text/javascript; charset=utf-8"),"/styles.css":("styles.css","text/css; charset=utf-8")}
class Handler(BaseHTTPRequestHandler):
    def send(self,code,data,kind="application/json"):
        if kind=="application/json":data=json.dumps(data,allow_nan=False).encode()
        self.send_response(code);self.send_header("Content-Type",kind);self.send_header("Content-Length",str(len(data)))
        self.send_header("Cache-Control","no-store")
        self.send_header("X-Content-Type-Options","nosniff")
        self.send_header("Referrer-Policy","no-referrer")
        self.send_header("X-Frame-Options","DENY")
        self.send_header("Content-Security-Policy","default-src 'self'; script-src 'self'; style-src 'self'; object-src 'none'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
        self.end_headers();self.wfile.write(data)
    def local_request(self, api=False):
        port=self.server.server_port
        hosts={f"127.0.0.1:{port}",f"localhost:{port}"}
        # Reject foreign Host headers to prevent browser DNS rebinding.
        if len(self.headers.get_all("Host",[]))!=1 or self.headers["Host"].lower() not in hosts:
            self.send(403,{"error":"Local host required"})
            return False
        origins=self.headers.get_all("Origin",[])
        if len(origins)>1 or (origins and origins[0] not in {"http://"+host for host in hosts}):
            self.send(403,{"error":"Local origin required"})
            return False
        if api and self.headers.get("Sec-Fetch-Site") == "cross-site":
            self.send(403,{"error":"Cross-site API request denied"})
            return False
        return True
    def do_GET(self):
        path=urlsplit(self.path).path
        if not self.local_request(api=path.startswith("/api/")):return
        if path in STATIC:
            name,kind=STATIC[path];self.send(200,(ROOT/"web"/name).read_bytes(),kind)
        elif path=="/api/device":
            info=device_info()
            info["native_ready"]=NATIVE is not None
            info["native_error"]=STARTUP_ERROR
            self.send(200,info)
        elif path=="/api/labs":self.send(200,LABS)
        elif path=="/api/report":
            self.send(200,current_report())
        elif path=="/api/repeatability":
            file=ROOT/"reports/repeatability.json"
            if not file.exists(): return self.send(200,{"experiments":[]})
            self.send(200,json.loads(file.read_text(encoding="utf-8")))
        elif path=="/api/history":
            self.send(200,{"experiments":history()})
        elif path=="/api/profilers":
            self.send(200,{"nsight_systems":bool(shutil.which("nsys")),"nsight_compute":bool(shutil.which("ncu")),"nvcc":bool(shutil.which("nvcc")),"note":"Tool discovery on PATH only; no profiler counters are collected."})
        elif path=="/api/source":self.send(200,{"source":(ROOT/"src/kernels.cu").read_text()})
        else:self.send(404,{"error":"Unknown route"})
    def do_POST(self):
        if self.path!="/api/run":return self.send(404,{"error":"Unknown route"})
        if not self.local_request(api=True): return
        if self.headers.get("Content-Type","").split(";")[0]!="application/json":return self.send(415,{"error":"JSON required"})
        try:
            if self.headers.get("Transfer-Encoding") or len(self.headers.get_all("Content-Length",[]))!=1:
                raise ValueError("Request length invalid")
            length=int(self.headers.get("Content-Length","0"))
            if not 0<length<=4096:raise ValueError("Request size invalid")
            request=json.loads(self.rfile.read(length))
            if not isinstance(request,dict) or set(request)-{"lab","size","repeats"}:raise ValueError("Invalid request")
            if NATIVE is None: return self.send(503,{"error":"GPU execution unavailable; inspect local setup."})
            result=run(NATIVE,request.get("lab"),request.get("size","medium"),request.get("repeats",15))
            save_run(result)
            self.send(200,result)
        except (ValueError,TypeError,KeyError) as e:self.send(400,{"error":str(e)})
        except Exception as e:self.send(500,{"error":str(e)})
def main():
    global NATIVE, STARTUP_ERROR
    try: NATIVE=Native()
    except Exception as exc:
        STARTUP_ERROR=str(exc)
        print("Native execution unavailable:", STARTUP_ERROR,flush=True)
    port=int(os.environ.get("AETHERION_PORT","8012"))
    if not 1<=port<=65535: raise ValueError("AETHERION_PORT must be within 1-65535")
    server=HTTPServer(("127.0.0.1",port),Handler)
    print(f"Aetherion: http://127.0.0.1:{port}",flush=True)
    try:server.serve_forever()
    finally:
        server.server_close()
        if NATIVE is not None:NATIVE.close()
if __name__=="__main__":main()

