import json
import sys
import tempfile
import threading
import unittest
from pathlib import Path
from unittest.mock import patch
from urllib.request import Request, urlopen
from urllib.error import HTTPError

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"src"))
import server
from benchmark import LABS

class APITests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory()
        root=Path(self.temp.name)
        self.files=patch.multiple(server,HISTORY=root/"history.json",LATEST=root/"latest.json",NATIVE=None)
        self.files.start()
        self.http=server.HTTPServer(("127.0.0.1",0),server.Handler)
        self.thread=threading.Thread(target=self.http.serve_forever,daemon=True)
        self.thread.start()
        self.url=f"http://127.0.0.1:{self.http.server_port}"
    def tearDown(self):
        self.http.shutdown()
        self.http.server_close()
        self.thread.join()
        self.files.stop()
        self.temp.cleanup()
    def req(self,path,body=None,headers=None):
        try:
            with urlopen(Request(self.url+path,data=body,headers=headers or {}),timeout=5) as response:
                return response.status,response.read(),response.headers
        except HTTPError as exc:
            with exc:
                return exc.code,exc.read(),exc.headers
    def test_routes_and_csp(self):
        status,body,headers=self.req("/")
        self.assertEqual(status,200)
        self.assertIn(b"Aetherion",body)
        self.assertIn("script-src 'self'",headers["Content-Security-Policy"])
        self.assertEqual(len(json.loads(self.req("/api/labs")[1])),10)
        self.assertEqual(self.req("/api/unknown")[0],404)
    def test_invalid_json_and_foreign_origin(self):
        self.assertEqual(self.req("/api/run",b"{}",{"Content-Type":"text/plain"})[0],415)
        self.assertEqual(self.req("/api/run",b"{}",{"Content-Type":"application/json","Origin":"https://example.org"})[0],403)
        self.assertEqual(self.req("/api/run",b"[]",{"Content-Type":"application/json"})[0],400)
        self.assertEqual(self.req("/api/run",b"x"*4097,{"Content-Type":"application/json"})[0],400)
    def test_local_host_origin_and_browser_controls(self):
        self.assertEqual(self.req("/api/history",headers={"Host":"attacker.example"})[0],403)
        self.assertEqual(self.req("/api/report",headers={"Origin":"https://example.org"})[0],403)
        self.assertEqual(self.req("/api/history",headers={"Sec-Fetch-Site":"cross-site"})[0],403)
        self.assertEqual(self.req("/api/history",headers={"Host":f"localhost:{self.http.server_port}"})[0],200)
        self.assertEqual(self.req("/api/run",b'{"lab":"gemm"}',{"Content-Type":"application/json","Origin":self.url})[0],503)
        headers=self.req("/")[2]
        self.assertEqual(headers["Referrer-Policy"],"no-referrer")
        self.assertEqual(headers["X-Frame-Options"],"DENY")
        self.assertIn("base-uri 'none'",headers["Content-Security-Policy"])
    def test_unavailable_gpu(self):
        self.assertEqual(self.req("/api/run",b'{"lab":"gemm"}',{"Content-Type":"application/json"})[0],503)
    def test_history_roundtrip(self):
        row={"lab":"gemm","size":"small","verified":True}
        server.save_run(row)
        self.assertEqual(server.history(),[row])
        self.assertEqual(json.loads(self.req("/api/history")[1])["experiments"],[row])
        self.assertTrue(server.LATEST.exists())
    def test_history_cap(self):
        for i in range(105):server.save_run({"index":i})
        self.assertEqual(len(server.history()),100)
        self.assertEqual(server.history()[0]["index"],5)
    def test_saved_evidence(self):
        report=json.loads(server.REPORT.read_text())
        self.assertEqual(set(r["lab"] for r in report["experiments"]),set(LABS))
        self.assertTrue(all(r["verified"] for r in report["experiments"]))
        repeat=json.loads(self.req("/api/repeatability")[1])
        self.assertEqual(len(repeat["experiments"]),30)
        self.assertTrue(repeat["verified"])
if __name__=="__main__":unittest.main()
