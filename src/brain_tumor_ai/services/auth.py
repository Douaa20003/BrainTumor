"""SQLite backed account, role and session services."""
import os
import re
import secrets
import sqlite3
import time
from contextlib import contextmanager
from pathlib import Path

import bcrypt

DB = Path(os.getenv("BRAIN_COUNCIL_DB", "data/brain_council.sqlite3"))
SESSION_SECONDS = int(os.getenv("BRAIN_COUNCIL_SESSION_SECONDS", "28800"))
LOCK_SECONDS = 900
MAX_FAILURES = 5
ROLES = {"admin", "chercheur", "étudiant", "patient"}


@contextmanager
def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c = sqlite3.connect(DB)
    c.row_factory = sqlite3.Row
    try:
        yield c
        c.commit()
    except Exception:
        c.rollback()
        raise
    finally:
        c.close()


def init_db():
    with _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY,name TEXT NOT NULL,password_hash TEXT NOT NULL,salt TEXT NOT NULL)")
        existing = {r[1] for r in c.execute("PRAGMA table_info(users)")}
        columns = [('first_name','TEXT'),('username','TEXT'),('phone','TEXT'),('cin','TEXT'),('sex','TEXT'),('purpose','TEXT'),('reason','TEXT'),('consent','INTEGER NOT NULL DEFAULT 0'),('role',"TEXT NOT NULL DEFAULT 'patient'"),('active','INTEGER NOT NULL DEFAULT 1')]
        for col, typ in columns:
            if col not in existing:
                c.execute(f"ALTER TABLE users ADD COLUMN {col} {typ}")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_username_unique ON users(username) WHERE username IS NOT NULL AND username != ''")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_cin_unique ON users(cin) WHERE cin IS NOT NULL AND cin != ''")
        c.execute("CREATE TABLE IF NOT EXISTS contact(id INTEGER PRIMARY KEY,name TEXT,email TEXT,subject TEXT,message TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE TABLE IF NOT EXISTS analyses(id INTEGER PRIMARY KEY,user_email TEXT,modality TEXT,result_json TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP,exam_id TEXT,status TEXT NOT NULL DEFAULT 'recorded',model_name TEXT)")
        c.execute("CREATE TABLE IF NOT EXISTS sessions(token TEXT PRIMARY KEY,user_email TEXT NOT NULL,created_at REAL NOT NULL,expires_at REAL NOT NULL,revoked INTEGER NOT NULL DEFAULT 0)")
        c.execute("CREATE TABLE IF NOT EXISTS login_attempts(identifier TEXT PRIMARY KEY,failures INTEGER NOT NULL,locked_until REAL NOT NULL DEFAULT 0)")
        c.execute("CREATE TABLE IF NOT EXISTS audit_log(id INTEGER PRIMARY KEY,actor TEXT,action TEXT NOT NULL,target TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE TABLE IF NOT EXISTS chat_history(id INTEGER PRIMARY KEY,user_email TEXT,role TEXT NOT NULL,content TEXT NOT NULL,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE TABLE IF NOT EXISTS chat_conversations(id INTEGER PRIMARY KEY,user_email TEXT NOT NULL,title TEXT NOT NULL DEFAULT 'Nouvelle conversation',is_legacy INTEGER NOT NULL DEFAULT 0,created_at TEXT DEFAULT CURRENT_TIMESTAMP,updated_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS chat_one_legacy_conversation ON chat_conversations(user_email) WHERE is_legacy=1")
        c.execute("CREATE TABLE IF NOT EXISTS chat_messages(id INTEGER PRIMARY KEY,conversation_id INTEGER NOT NULL REFERENCES chat_conversations(id) ON DELETE CASCADE,role TEXT NOT NULL CHECK(role IN ('user','assistant')),content TEXT NOT NULL,created_at TEXT DEFAULT CURRENT_TIMESTAMP,legacy_id INTEGER UNIQUE)")
        c.execute("CREATE INDEX IF NOT EXISTS chat_messages_conversation_order ON chat_messages(conversation_id,id)")
        c.execute(
            "CREATE TABLE IF NOT EXISTS patients("
            "id INTEGER PRIMARY KEY, owner_email TEXT NOT NULL REFERENCES users(email), "
            "patient_id TEXT NOT NULL COLLATE NOCASE, first_name TEXT NOT NULL, "
            "last_name TEXT NOT NULL, age INTEGER NOT NULL CHECK(age BETWEEN 0 AND 120), "
            "sex TEXT NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "UNIQUE(owner_email,patient_id), UNIQUE(id,owner_email))"
        )
        c.execute("CREATE INDEX IF NOT EXISTS patients_owner_name ON patients(owner_email,last_name,first_name)")
        c.execute(
            "CREATE TABLE IF NOT EXISTS examinations("
            "exam_id TEXT PRIMARY KEY, patient_pk INTEGER NOT NULL, owner_email TEXT NOT NULL, "
            "first_name TEXT NOT NULL, last_name TEXT NOT NULL, age INTEGER NOT NULL CHECK(age BETWEEN 0 AND 120), "
            "sex TEXT NOT NULL, scan_date TEXT NOT NULL, clinical_notes TEXT NOT NULL DEFAULT '', "
            "modality TEXT NOT NULL, file_name TEXT NOT NULL, mime_type TEXT NOT NULL, "
            "image_width INTEGER NOT NULL CHECK(image_width>0), "
            "image_height INTEGER NOT NULL CHECK(image_height>0), image_sha256 TEXT NOT NULL, "
            "image_data BLOB NOT NULL, created_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP, "
            "FOREIGN KEY(patient_pk,owner_email) REFERENCES patients(id,owner_email))"
        )
        c.execute("CREATE INDEX IF NOT EXISTS examinations_owner_patient ON examinations(owner_email,patient_pk,scan_date DESC)")
        # The original flat history has no conversation boundaries. Preserve it in one
        # clearly named imported conversation per user, without duplicating rows.
        for row in c.execute("SELECT DISTINCT user_email FROM chat_history WHERE user_email IS NOT NULL").fetchall():
            c.execute("INSERT OR IGNORE INTO chat_conversations(user_email,title,is_legacy) VALUES(?,?,1)", (row[0], "Historique importe"))
            legacy_conversation = c.execute("SELECT id FROM chat_conversations WHERE user_email=? AND is_legacy=1", (row[0],)).fetchone()[0]
            c.execute("INSERT OR IGNORE INTO chat_messages(conversation_id,role,content,created_at,legacy_id) SELECT ?,role,content,created_at,id FROM chat_history WHERE user_email=?", (legacy_conversation,row[0]))
        for address in (x.strip().lower() for x in os.getenv("BRAIN_COUNCIL_ADMIN_EMAILS","").split(",") if x.strip()):
            c.execute("UPDATE users SET role='admin' WHERE email=?", (address,))
        c.execute("PRAGMA user_version=4")


def _audit(actor, action, target=None):
    with _conn() as c:
        c.execute("INSERT INTO audit_log(actor,action,target) VALUES(?,?,?)", (actor, action, target))


def register(name, email, password, *, first_name='', username='', phone='', cin='', sex='', purpose='', reason='', consent=True):
    name = name.strip(); email = email.strip().lower(); username = username.strip(); cin = cin.strip().upper()
    if not name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email) or len(password) < 10:
        raise ValueError("Nom, e-mail valide et mot de passe de 10 caractères minimum requis.")
    if len(password.encode("utf-8")) > 72: raise ValueError("Le mot de passe ne peut pas dépasser 72 octets avec bcrypt.")
    if not consent: raise ValueError("Le consentement est requis.")
    if purpose and purpose not in {"Chercheur", "Étudiant", "Patient"}: raise ValueError("Rôle invalide.")
    if phone and not re.fullmatch(r"[+0-9 ()-]{7,20}", phone): raise ValueError("Numéro de téléphone invalide.")
    digest = bcrypt.hashpw(password.encode(), bcrypt.gensalt(rounds=12)).decode()
    try:
        with _conn() as c:
            c.execute("INSERT INTO users(email,name,password_hash,salt,first_name,username,phone,cin,sex,purpose,reason,consent,role) VALUES(?,?,?,?,?,?,?,?,?,?,?,?,?)", (email,name,digest,"",first_name.strip(),username or None,phone or None,cin or None,sex or None,purpose or None,reason.strip() or None,int(consent),purpose.lower() if purpose else "patient"))
        _audit(email, "register", email)
    except sqlite3.IntegrityError as e:
        if 'username' in str(e).lower(): raise ValueError("Ce nom d’utilisateur est déjà utilisé.") from e
        if 'cin' in str(e).lower(): raise ValueError("Ce CIN est déjà associé à un compte.") from e
        raise ValueError("Cette adresse e-mail est déjà inscrite.") from e


def authenticate(identifier, password):
    identifier = identifier.strip().lower()
    now = time.time()
    with _conn() as c:
        attempt = c.execute("SELECT failures,locked_until FROM login_attempts WHERE identifier=?", (identifier,)).fetchone()
        if attempt and attempt['locked_until'] > now: return None
        row = c.execute("SELECT email,password_hash FROM users WHERE (lower(email)=? OR lower(username)=? OR phone=?) AND active=1", (identifier,identifier,identifier)).fetchone()
        ok = False
        if row:
            stored = row['password_hash']
            if stored.startswith("$2"):
                ok = bcrypt.checkpw(password.encode(), stored.encode())
            else:  # migrate older PBKDF2 accounts only after a valid login
                import hashlib, hmac
                legacy = c.execute("SELECT salt FROM users WHERE email=?", (row['email'],)).fetchone()[0]
                got = hashlib.pbkdf2_hmac("sha256", password.encode(), bytes.fromhex(legacy), 240000).hex()
                ok = hmac.compare_digest(got, stored)
                if ok: c.execute("UPDATE users SET password_hash=?,salt='' WHERE email=?", (bcrypt.hashpw(password.encode(),bcrypt.gensalt(rounds=12)).decode(),row['email']))
        if ok:
            c.execute("DELETE FROM login_attempts WHERE identifier=?", (identifier,))
        else:
            failures = (attempt['failures'] if attempt and attempt['locked_until'] <= now else 0) + 1
            c.execute("INSERT INTO login_attempts(identifier,failures,locked_until) VALUES(?,?,?) ON CONFLICT(identifier) DO UPDATE SET failures=excluded.failures,locked_until=excluded.locked_until", (identifier,failures,now + LOCK_SECONDS if failures >= MAX_FAILURES else 0))
    _audit(row['email'] if ok else None, "login_success" if ok else "login_failure", identifier)
    return row['email'] if ok else None


def create_session(email):
    token = secrets.token_urlsafe(32); now = time.time()
    with _conn() as c:
        c.execute("INSERT INTO sessions(token,user_email,created_at,expires_at) SELECT ?,email,?,? FROM users WHERE email=? AND active=1", (token,now,now+SESSION_SECONDS,email.lower()))
        if c.total_changes != 1: raise ValueError("Compte inactif ou introuvable.")
    return token


def validate_session(token):
    if not token: return None
    with _conn() as c:
        row = c.execute("SELECT s.user_email FROM sessions s JOIN users u ON u.email=s.user_email WHERE s.token=? AND s.revoked=0 AND s.expires_at>? AND u.active=1", (token,time.time())).fetchone()
    return row['user_email'] if row else None


def revoke_session(token):
    if token:
        with _conn() as c: c.execute("UPDATE sessions SET revoked=1 WHERE token=?", (token,))


def get_user_profile(email):
    with _conn() as c:
        row = c.execute("SELECT email,name,first_name,username,phone,cin,sex,purpose,reason,role,active FROM users WHERE email=?", (email.strip().lower(),)).fetchone()
    return dict(row) if row else None


def update_user_profile(email, *, name, first_name, phone='', cin='', sex='', purpose=''):
    if not name.strip() or not first_name.strip(): raise ValueError("Le prénom et le nom sont obligatoires.")
    if phone and not re.fullmatch(r"[+0-9 ()-]{7,20}", phone): raise ValueError("Numéro de téléphone invalide.")
    try:
        with _conn() as c:
            cur = c.execute("UPDATE users SET name=?,first_name=?,phone=?,cin=?,sex=?,purpose=? WHERE email=?", (name.strip(),first_name.strip(),phone.strip() or None,cin.strip().upper() or None,sex or None,purpose or None,email.strip().lower()))
            if cur.rowcount != 1: raise ValueError("Compte introuvable.")
        _audit(email, "profile_update", email)
    except sqlite3.IntegrityError as e: raise ValueError("Ce CIN est déjà associé à un compte.") from e


def change_password(email, current_password, new_password):
    with _conn() as c: row = c.execute("SELECT password_hash FROM users WHERE email=?", (email.lower(),)).fetchone()
    valid = False
    if row:
        if row['password_hash'].startswith("$2"):
            valid = bcrypt.checkpw(current_password.encode(), row['password_hash'].encode())
        else:
            import hashlib, hmac
            with _conn() as c: salt = c.execute("SELECT salt FROM users WHERE email=?", (email.lower(),)).fetchone()[0]
            valid = hmac.compare_digest(hashlib.pbkdf2_hmac("sha256",current_password.encode(),bytes.fromhex(salt),240000).hex(),row['password_hash'])
    if not valid: raise ValueError("Le mot de passe actuel est incorrect.")
    if len(new_password) < 10: raise ValueError("Le nouveau mot de passe doit contenir au moins 10 caractères.")
    if len(new_password.encode("utf-8")) > 72: raise ValueError("Le mot de passe ne peut pas dépasser 72 octets avec bcrypt.")
    with _conn() as c:
        c.execute("UPDATE users SET password_hash=? WHERE email=?", (bcrypt.hashpw(new_password.encode(),bcrypt.gensalt(rounds=12)).decode(),email.lower()))
        c.execute("UPDATE sessions SET revoked=1 WHERE user_email=?", (email.lower(),))
    _audit(email, "password_change", email)


def delete_user(email):
    normalized = email.strip().lower()
    with _conn() as c:
        c.execute("DELETE FROM examinations WHERE owner_email=?", (normalized,))
        c.execute("DELETE FROM patients WHERE owner_email=?", (normalized,))
        c.execute("DELETE FROM analyses WHERE lower(user_email)=?", (normalized,)); c.execute("DELETE FROM chat_history WHERE lower(user_email)=?", (normalized,)); c.execute("DELETE FROM chat_messages WHERE conversation_id IN (SELECT id FROM chat_conversations WHERE lower(user_email)=?)", (normalized,)); c.execute("DELETE FROM chat_conversations WHERE lower(user_email)=?", (normalized,)); c.execute("UPDATE sessions SET revoked=1 WHERE user_email=?", (normalized,)); cur = c.execute("DELETE FROM users WHERE lower(email)=?", (normalized,))
        if cur.rowcount != 1: raise ValueError("Compte introuvable.")
    _audit(normalized, "account_delete", normalized)


def admin_users(actor):
    require_role(actor, "admin")
    with _conn() as c:
        return [dict(r) for r in c.execute("SELECT email,name,first_name,role,active FROM users ORDER BY email")]


def require_role(email, *allowed):
    profile = get_user_profile(email)
    if not profile or not profile["active"] or profile["role"] not in allowed:
        raise PermissionError("Accès refusé pour ce rôle.")
    return profile


def set_user_role(actor, target, role):
    require_role(actor, "admin")
    if role not in ROLES: raise ValueError("Rôle invalide.")
    with _conn() as c:
        cur = c.execute("UPDATE users SET role=?,purpose=? WHERE email=?", (role,role,target.lower()))
        if cur.rowcount != 1: raise ValueError("Compte introuvable.")
    _audit(actor, "role_change", target.lower())


def set_user_active(actor, target, active):
    require_role(actor, "admin")
    with _conn() as c:
        cur = c.execute("UPDATE users SET active=? WHERE email=?", (int(bool(active)),target.lower()))
        if cur.rowcount != 1: raise ValueError("Compte introuvable.")
        if not active: c.execute("UPDATE sessions SET revoked=1 WHERE user_email=?", (target.lower(),))
    _audit(actor, "account_status_change", target.lower())


def admin_delete_user(actor, target):
    require_role(actor, "admin")
    target = target.strip().lower()
    if target == actor.strip().lower(): raise ValueError("Un administrateur ne peut pas supprimer son propre compte depuis cette page.")
    with _conn() as c:
        count = c.execute("SELECT count(*) FROM users WHERE role='admin' AND active=1").fetchone()[0]
        row = c.execute("SELECT role,active FROM users WHERE email=?", (target,)).fetchone()
        if not row: raise ValueError("Compte introuvable.")
        if row['role']=='admin' and row['active'] and count<=1: raise ValueError("Le dernier administrateur actif ne peut pas être supprimé.")
    delete_user(target)
    _audit(actor, "admin_account_delete", target)


__all__ = [
    "init_db", "register", "authenticate",
    "create_session", "validate_session", "revoke_session",
    "get_user_profile", "update_user_profile", "change_password", "delete_user",
    "admin_users", "require_role", "set_user_role", "set_user_active", "admin_delete_user",
]
