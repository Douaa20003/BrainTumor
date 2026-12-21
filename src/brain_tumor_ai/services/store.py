import json
from .auth import _conn
def add_message(name,email,subject,message):
    with _conn() as c:c.execute("INSERT INTO contact(name,email,subject,message) VALUES(?,?,?,?)",(name,email,subject,message))
def recent_history(user):
    with _conn() as c:return [dict(r) for r in c.execute("SELECT id,modality,exam_id,status,model_name,result_json,created_at FROM analyses WHERE user_email=? ORDER BY id DESC LIMIT 50",(user,))]
def add_analysis(user,modality,result,*,exam_id=None,status="completed",model_name=None):
    with _conn() as c:
        cursor=c.execute("INSERT INTO analyses(user_email,modality,result_json,exam_id,status,model_name) VALUES(?,?,?,?,?,?)",(user,modality,json.dumps(result,ensure_ascii=False),exam_id,status,model_name))
        return cursor.lastrowid
def analysis_summary(user):
    with _conn() as c:
        total=c.execute("SELECT count(*) FROM analyses WHERE user_email=?",(user,)).fetchone()[0]
        rows=c.execute("SELECT modality,count(*) n FROM analyses WHERE user_email=? GROUP BY modality",(user,)).fetchall()
    return {'total':total,**{r['modality']:r['n'] for r in rows}}

def add_chat_message(user, role, content):
    if role not in {"user", "assistant"}: raise ValueError("Rôle de message invalide.")
    if len(content) > 8000: raise ValueError("Message trop long.")
    with _conn() as c:
        c.execute("INSERT INTO chat_history(user_email,role,content) VALUES(?,?,?)", (user,role,content))

def chat_history(user, limit=40):
    with _conn() as c:
        return [dict(r) for r in c.execute("SELECT role,content,created_at FROM chat_history WHERE user_email=? ORDER BY id DESC LIMIT ?", (user,min(max(int(limit),1),100)))][::-1]
