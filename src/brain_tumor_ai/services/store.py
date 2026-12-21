import json
from .auth import _conn
def add_message(name,email,subject,message):
    with _conn() as c:c.execute("INSERT INTO contact(name,email,subject,message) VALUES(?,?,?,?)",(name,email,subject,message))
def recent_history(user):
    with _conn() as c:return [dict(r) for r in c.execute("SELECT modality,result_json,created_at FROM analyses WHERE user_email=? ORDER BY id DESC LIMIT 50",(user,))]
def add_analysis(user,modality,result):
    with _conn() as c:c.execute("INSERT INTO analyses(user_email,modality,result_json) VALUES(?,?,?)",(user,modality,json.dumps(result,ensure_ascii=False)))
def analysis_summary(user):
    with _conn() as c:
        total=c.execute("SELECT count(*) FROM analyses WHERE user_email=?",(user,)).fetchone()[0]
        rows=c.execute("SELECT modality,count(*) n FROM analyses WHERE user_email=? GROUP BY modality",(user,)).fetchall()
    return {'total':total,**{r['modality']:r['n'] for r in rows}}
