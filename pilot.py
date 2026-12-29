import csv,io,re,sqlite3
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path
FIELDS=['Код','Роль','Участок работы','Пакет','Этикетка','Журнал','Время, с','Понятность, 1–5','Затруднение','Предложение','Дата']
OUTCOMES=['Самостоятельно','С подсказкой','Не выполнено']
ROLES=['Контролёр ОТК','Оператор линии / упаковщик','Технолог','Руководитель малого производства']
@contextmanager
def connect(path):
    db = sqlite3.connect(path)
    try:
        with db:
            yield db
    finally:
        db.close()

def init(db):
    db.execute('CREATE TABLE IF NOT EXISTS pilot (code TEXT PRIMARY KEY, role TEXT, site TEXT, a TEXT, b TEXT, c TEXT, seconds INTEGER, rating INTEGER, problem TEXT, suggestion TEXT, created TEXT)')
def record(path,q):
    code=q['code'].strip().upper()
    if not re.fullmatch(r'P[0-9]{2,3}',code) or q['role'] not in ROLES or not q['site'].strip() or q.get('real') is not True:
        raise ValueError('Укажите код P01–P999, роль, участок работы и подтвердите реальную сессию.')
    tasks=q['tasks']
    if len(tasks)!=3 or any(t not in OUTCOMES for t in tasks):raise ValueError('Оцените три задания')
    sec=int(q['seconds']);rate=int(q['rating'])
    if not 1<=sec<=86400 or rate not in range(1,6):raise ValueError('Проверьте время и оценку')
    try:
        with connect(path) as db:
            init(db);db.execute('INSERT INTO pilot VALUES (?,?,?,?,?,?,?,?,?,?,?)',(code,q['role'],q['site'][:120],*tasks,sec,rate,q.get('problem','')[:500],q.get('suggestion','')[:500],datetime.now().isoformat(timespec='seconds')))
    except sqlite3.IntegrityError:raise ValueError('Этот код участника уже зарегистрирован')
def rows(path):
    with connect(path) as db:
        init(db);return db.execute('SELECT * FROM pilot ORDER BY code').fetchall()
def summary(path):
    data=rows(path);n=len(data)
    return dict(n=n,independent=sum(all(t==OUTCOMES[0] for t in row[3:6]) for row in data),task_counts=[sum(r[j]==OUTCOMES[0] for r in data) for j in [3,4,5]],rating=round(sum(r[7] for r in data)/n,2) if n else None)
def export(path):
    s=io.StringIO();w=csv.writer(s,delimiter=';');w.writerow(FIELDS)
    for row in rows(path):w.writerow(["'"+x if isinstance(x,str) and x.startswith(('=','+','-','@','\t','\r')) else x for x in row])
    return s.getvalue().encode('utf-8-sig')
