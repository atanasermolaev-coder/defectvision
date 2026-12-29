import base64, csv, io, json, sqlite3, uuid, webbrowser
from datetime import datetime
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import unquote,urlparse
from threading import Timer
import pilot
import cv2
import numpy as np
from detector import Detector, ROOT, CLASSES

DB=ROOT/'inspections.sqlite3'
def init_db():
    with pilot.connect(DB) as db:
        db.execute("CREATE TABLE IF NOT EXISTS checks (id TEXT PRIMARY KEY, created TEXT, source TEXT, suggestions TEXT, decision TEXT, note TEXT)")
def journal():
    with pilot.connect(DB) as db:
        return db.execute("SELECT created,source,suggestions,decision,note FROM checks WHERE decision IS NOT NULL ORDER BY created DESC").fetchall()

class Handler(BaseHTTPRequestHandler):
    def send(self,code,body,mime):
        self.send_response(code);self.send_header('Content-Type',mime);self.send_header('Content-Length',str(len(body)));self.send_header('Cache-Control','no-store');self.end_headers();self.wfile.write(body)
    def data(self,obj,code=200):
        self.send(code,json.dumps(obj,ensure_ascii=False).encode(),'application/json; charset=utf-8')
    def do_GET(self):
        path=unquote(urlparse(self.path).path)
        if path=='/pilot': return self.send(200,(ROOT/'pilot.html').read_bytes(),'text/html; charset=utf-8')
        if path=='/pilot-summary': return self.data(pilot.summary(DB))
        if path=='/pilot.csv': return self.send(200,pilot.export(DB),'text/csv; charset=utf-8')
        if path=='/': return self.send(200,(ROOT/'index.html').read_bytes(),'text/html; charset=utf-8')
        if path=='/config': return self.data(dict(classes=CLASSES,examples=sorted(p.name for p in (ROOT/'examples').glob('*.jpg'))))
        if path.startswith('/examples/') and path[10:] in {p.name for p in (ROOT/'examples').glob('*.jpg')}:
            return self.send(200,(ROOT/'examples'/path[10:]).read_bytes(),'image/jpeg')
        if path=='/journal': return self.data(journal())
        if path=='/journal.csv':
            out=io.StringIO();wr=csv.writer(out,delimiter=';');wr.writerow(['Время','Источник','Подсказки (JSON)','Решение','Комментарий'])
            for row in journal():wr.writerow([("'"+s if isinstance(s,str) and s.startswith(('=','+','-','@','\t','\r')) else s) for s in row])
            return self.send(200,out.getvalue().encode('utf-8-sig'),'text/csv; charset=utf-8')
        self.data({'error':'Не найдено'},404)
    def do_POST(self):
        try:
            if self.headers.get_content_type()!='application/json': raise ValueError('Требуется JSON')
            size=int(self.headers.get('Content-Length',0))
            if not 1<=size<=16_000_000:raise ValueError('Превышен размер файла')
            req=json.loads(self.rfile.read(size))
            if self.path=='/pilot-record':
                pilot.record(DB,req);return self.data({'ok':True})
            if self.path=='/inspect':
                raw=base64.b64decode(req['image'],validate=True)
                image=cv2.imdecode(np.frombuffer(raw,np.uint8),1)
                if image is None or min(image.shape[:2])<24 or max(image.shape[:2])/min(image.shape[:2])>6:raise ValueError('Нужна фотография товара')
                predicted=self.server.model.predict(image);key=str(uuid.uuid4())
                with pilot.connect(DB) as db:
                    db.execute('INSERT INTO checks VALUES (?,?,?,?,NULL,NULL)',(key,datetime.now().isoformat(timespec='seconds'),str(req['source'])[:160],json.dumps(predicted)))
                return self.data({'id':key,'detections':predicted})
            if self.path=='/decision':
                decision=req['decision']
                if decision not in ['Брак','Годен','Ручной осмотр']:raise ValueError('Выберите решение')
                with pilot.connect(DB) as db:
                    changed=db.execute('UPDATE checks SET decision=?,note=? WHERE id=? AND decision IS NULL',(decision,str(req.get('note',''))[:500],req['id']))
                    if changed.rowcount!=1:raise ValueError('Проверка уже сохранена или не найдена')
                return self.data({'ok':True})
            return self.data({'error':'Не найдено'},404)
        except (ValueError,KeyError,TypeError,cv2.error) as e:self.data({'error':str(e)},400)
def serve():
    init_db();server=ThreadingHTTPServer(('127.0.0.1',0),Handler);server.model=Detector()
    url='http://127.0.0.1:'+str(server.server_port)
    print(url,flush=True);Timer(.6,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:pass
    finally:server.server_close()
if __name__=='__main__':serve()

