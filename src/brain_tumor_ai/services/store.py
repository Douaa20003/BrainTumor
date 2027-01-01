import json
from collections import Counter

from .auth import _conn


def _prediction_items(raw_result, analysis_id, errors):
    try:
        result = json.loads(raw_result)
    except (json.JSONDecodeError, TypeError):
        errors.append(f"Les résultats de l'analyse #{analysis_id} ne sont pas un JSON lisible.")
        return None, []
    if isinstance(result, list):
        items = result
    elif isinstance(result, dict):
        items = result.get("predictions")
        if items is None and "label" in result:
            items = [result]
        if not isinstance(items, list):
            errors.append(f"Les résultats de l'analyse #{analysis_id} ne contiennent pas de prédictions structurées.")
            return result, []
    else:
        errors.append(f"Les résultats de l'analyse #{analysis_id} n'ont pas de structure reconnue.")
        return None, []
    valid_items = [item for item in items if isinstance(item, dict)]
    if len(valid_items) != len(items):
        errors.append(f"Certains résultats de l'analyse #{analysis_id} sont ignorés car leur structure est invalide.")
    return result, valid_items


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

def dashboard_metrics(user, *, admin=False):
    """Return dashboard counts and activity from persisted application records."""
    user = user.strip().lower()
    if admin:
        from .auth import require_role
        require_role(user, "admin")
    analysis_filter = "" if admin else " WHERE user_email=?"
    conversation_filter = "" if admin else " WHERE user_email=?"
    owner_params = [] if admin else [user]
    with _conn() as c:
        conversation_total = c.execute(
            "SELECT count(*) FROM chat_conversations" + conversation_filter, owner_params
        ).fetchone()[0]
        conversations_recent = c.execute(
            "SELECT count(*) FROM chat_conversations"
            + (" WHERE " if admin else " WHERE user_email=? AND ")
            + "updated_at>=datetime('now','-7 days')",
            owner_params,
        ).fetchone()[0]
        analysis_total = c.execute(
            "SELECT count(*) FROM analyses" + analysis_filter, owner_params
        ).fetchone()[0]
        analysis_records = c.execute(
            "SELECT id,modality,result_json,created_at,status,model_name,user_email FROM analyses"
            + analysis_filter
            + " ORDER BY id DESC",
            owner_params,
        ).fetchall()
        statuses = c.execute(
            "SELECT status,count(*) n FROM analyses"
            + analysis_filter
            + (" WHERE " if admin else " AND ")
            + "status IS NOT NULL GROUP BY status",
            owner_params,
        ).fetchall()
        activity = c.execute(
            "SELECT day,kind,count(*) n FROM ("
            "SELECT date(created_at) day,'Analyses' kind FROM analyses"
            + analysis_filter
            + (" WHERE " if admin else " AND ")
            + "date(created_at)>=date('now','-29 days') "
            "UNION ALL "
            "SELECT date(updated_at) day,'Conversations' kind FROM chat_conversations"
            + conversation_filter
            + (" WHERE " if admin else " AND ")
            + "date(updated_at)>=date('now','-29 days')"
            ") GROUP BY day,kind ORDER BY day,kind",
            owner_params + owner_params,
        ).fetchall()
        analysis_trend = c.execute(
            "SELECT "
            "sum(CASE WHEN date(created_at)>=date('now','-6 days') THEN 1 ELSE 0 END) current, "
            "sum(CASE WHEN date(created_at)>=date('now','-13 days') AND date(created_at)<date('now','-6 days') THEN 1 ELSE 0 END) previous "
            "FROM analyses" + analysis_filter,
            owner_params,
        ).fetchone()
        conversation_trend = c.execute(
            "SELECT "
            "sum(CASE WHEN date(updated_at)>=date('now','-6 days') THEN 1 ELSE 0 END) current, "
            "sum(CASE WHEN date(updated_at)>=date('now','-13 days') AND date(updated_at)<date('now','-6 days') THEN 1 ELSE 0 END) previous "
            "FROM chat_conversations" + conversation_filter,
            owner_params,
        ).fetchone()
        recent = c.execute(
            "SELECT * FROM ("
            "SELECT 'Analyse' kind,coalesce(model_name,modality) name,coalesce(status,'recorded') status,created_at,user_email FROM analyses"
            + analysis_filter
            + " UNION ALL "
            "SELECT 'Conversation' kind,"
            + ("'Conversation'" if admin else "title")
            + " name,'active' status,updated_at created_at,user_email FROM chat_conversations"
            + conversation_filter
            + ") ORDER BY created_at DESC LIMIT 8",
            owner_params + owner_params,
        ).fetchall()
        users = None
        if admin:
            row = c.execute("SELECT count(*) total,sum(CASE WHEN active=1 THEN 1 ELSE 0 END) active FROM users").fetchone()
            users = {"total": int(row["total"] or 0), "active": int(row["active"] or 0)}

    analyses_by_modality = Counter()
    predicted_classes = Counter()
    mri_images_analyzed = 0
    mri_volumes_analyzed = 0
    analysis_data_errors = []
    analysis_history = []
    for row in analysis_records:
        modality = row["modality"] or "Non spécifiée"
        status = row["status"] or "recorded"
        analyses_by_modality[modality] += 1
        analysis_history.append(
            {
                "id": int(row["id"]),
                "modality": modality,
                "model": row["model_name"] or modality,
                "created_at": row["created_at"],
                "status": status,
                "user_email": row["user_email"] if admin else None,
            }
        )
        if status.casefold() not in {"completed", "complete", "success"}:
            continue
        result, items = _prediction_items(row["result_json"], row["id"], analysis_data_errors)
        if result is None:
            continue
        labels = [str(item["label"]).strip() for item in items if item.get("label") is not None and str(item["label"]).strip()]
        for label in labels:
            predicted_classes[(modality, label)] += 1

        explicit_input_count = result.get("input_count") if isinstance(result, dict) else None
        if explicit_input_count is not None and (
            isinstance(explicit_input_count, bool)
            or not isinstance(explicit_input_count, int)
            or explicit_input_count < 0
        ):
            analysis_data_errors.append(
                f"Le nombre d'entrées de l'analyse #{row['id']} est invalide et n'est pas compté."
            )
            continue
        input_count = explicit_input_count if explicit_input_count is not None else len(items)
        if modality.casefold() in {"irm 2d", "mri 2d"}:
            mri_images_analyzed += input_count
        elif modality.casefold() in {"irm 3d", "mri 3d"}:
            mri_volumes_analyzed += input_count

    return {
        "documents": None,
        "conversations": int(conversation_total),
        "recent_conversations": int(conversations_recent),
        "analyses": int(analysis_total),
        "analysis_statuses": {row["status"]: int(row["n"]) for row in statuses},
        "trends": {
            "analyses": {"current": int(analysis_trend["current"] or 0), "previous": int(analysis_trend["previous"] or 0)},
            "conversations": {"current": int(conversation_trend["current"] or 0), "previous": int(conversation_trend["previous"] or 0)},
        },
        "users": users,
        "activity_by_day": [dict(row) for row in activity],
        "recent_activity": [dict(row) for row in recent],
        "analysis_by_modality": [
            {"modality": modality, "analyses": count}
            for modality, count in sorted(analyses_by_modality.items())
        ],
        "mri_images_analyzed": mri_images_analyzed,
        "mri_volumes_analyzed": mri_volumes_analyzed,
        "predicted_class_distribution": [
            {"modality": modality, "class": label, "count": count}
            for (modality, label), count in sorted(predicted_classes.items())
        ],
        "analysis_history": analysis_history[:10],
        "analysis_data_errors": analysis_data_errors,
    }

def list_conversations(user):
    with _conn() as c:
        return [dict(r) for r in c.execute("SELECT id,title,created_at,updated_at FROM chat_conversations WHERE user_email=? ORDER BY updated_at DESC,id DESC", (user,))]

def create_conversation(user, title="Nouvelle conversation"):
    with _conn() as c:
        cursor=c.execute("INSERT INTO chat_conversations(user_email,title,is_legacy) VALUES(?,?,0)", (user,title[:80]))
        return cursor.lastrowid

def add_chat_message(user, role, content, conversation_id=None):
    if role not in {"user", "assistant"}: raise ValueError("Rôle de message invalide.")
    if len(content) > 8000: raise ValueError("Message trop long.")
    with _conn() as c:
        if conversation_id is None:
            row=c.execute("SELECT id FROM chat_conversations WHERE user_email=? AND is_legacy=0 ORDER BY updated_at DESC,id DESC LIMIT 1",(user,)).fetchone()
            conversation_id=row[0] if row else c.execute("INSERT INTO chat_conversations(user_email,title) VALUES(?,?)",(user,"Nouvelle conversation")).lastrowid
        owner=c.execute("SELECT id,title FROM chat_conversations WHERE id=? AND user_email=?",(conversation_id,user)).fetchone()
        if owner is None: raise ValueError("Conversation introuvable pour ce compte.")
        c.execute("INSERT INTO chat_messages(conversation_id,role,content) VALUES(?,?,?)", (conversation_id,role,content))
        title=owner["title"]
        if role=="user" and title=="Nouvelle conversation":
            title=" ".join(content.split())[:56] or "Nouvelle conversation"
        c.execute("UPDATE chat_conversations SET title=?,updated_at=CURRENT_TIMESTAMP WHERE id=?",(title,conversation_id))

def chat_history(user, limit=40, conversation_id=None):
    with _conn() as c:
        amount=min(max(int(limit),1),100)
        if conversation_id is not None:
            return [dict(r) for r in c.execute("SELECT m.role,m.content,m.created_at FROM chat_messages m JOIN chat_conversations v ON v.id=m.conversation_id WHERE v.user_email=? AND v.id=? ORDER BY m.id DESC LIMIT ?",(user,conversation_id,amount))][::-1]
        return [dict(r) for r in c.execute("SELECT m.role,m.content,m.created_at FROM chat_messages m JOIN chat_conversations v ON v.id=m.conversation_id WHERE v.user_email=? ORDER BY m.id DESC LIMIT ?",(user,amount))][::-1]
