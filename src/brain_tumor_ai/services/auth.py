import os, sqlite3, hashlib, hmac, re
from pathlib import Path
DB = Path(os.getenv("BRAIN_COUNCIL_DB", "data/brain_council.sqlite3"))
def _conn():
    DB.parent.mkdir(parents=True, exist_ok=True)
    c=sqlite3.connect(DB); c.row_factory=sqlite3.Row; return c
def init_db():
    with _conn() as c:
        c.execute("CREATE TABLE IF NOT EXISTS users(email TEXT PRIMARY KEY,name TEXT NOT NULL,password_hash TEXT NOT NULL,salt TEXT NOT NULL)")
        existing={r[1] for r in c.execute("PRAGMA table_info(users)")}
        for col,typ in [('first_name','TEXT'),('username','TEXT'),('phone','TEXT'),('cin','TEXT'),('sex','TEXT'),('purpose','TEXT'),('reason','TEXT'),('consent','INTEGER NOT NULL DEFAULT 0')]:
            if col not in existing:c.execute(f"ALTER TABLE users ADD COLUMN {col} {typ}")
        c.execute("CREATE UNIQUE INDEX IF NOT EXISTS users_username_unique ON users(username) WHERE username IS NOT NULL AND username != ''")
        c.execute("CREATE TABLE IF NOT EXISTS contact(id INTEGER PRIMARY KEY, name TEXT,email TEXT,subject TEXT,message TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
        c.execute("CREATE TABLE IF NOT EXISTS analyses(id INTEGER PRIMARY KEY,user_email TEXT,modality TEXT,result_json TEXT,created_at TEXT DEFAULT CURRENT_TIMESTAMP)")
def register(name,email,password,*,first_name='',username='',phone='',cin='',sex='',purpose='',reason='',consent=True):
    name=name.strip();email=email.strip().lower();username=username.strip();cin=cin.strip().upper()
    if not name or not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+",email) or len(password)<10:raise ValueError("Nom, email valide et mot de passe de 10 caract\u00e8res minimum requis.")
    if not consent:raise ValueError("Le consentement est requis.")
    if phone and not re.fullmatch(r"[+0-9 ()-]{7,20}",phone):raise ValueError("Num\u00e9ro de t\u00e9l\u00e9phone invalide.")
    salt=os.urandom(16);digest=hashlib.pbkdf2_hmac("sha256",password.encode(),salt,240000)
    try:
        with _conn() as c:c.execute("INSERT INTO users(email,name,password_hash,salt,first_name,username,phone,cin,sex,purpose,reason,consent) VALUES(?,?,?,?,?,?,?,?,?,?,?,?)",(email,name,digest.hex(),salt.hex(),first_name.strip(),username or None,phone or None,cin or None,sex or None,purpose or None,reason.strip() or None,int(consent)))
    except sqlite3.IntegrityError as e:
        if 'username' in str(e).lower():raise ValueError("Ce nom d\u2019utilisateur est d\u00e9j\u00e0 utilis\u00e9.")
        raise ValueError("Cette adresse email est d\u00e9j\u00e0 inscrite.")
def authenticate(identifier,password):
    identifier=identifier.strip().lower()
    with _conn() as c:row=c.execute("SELECT email,password_hash,salt FROM users WHERE lower(email)=? OR lower(username)=? OR phone=?",(identifier,identifier,identifier)).fetchone()
    if not row:return None
    got=hashlib.pbkdf2_hmac("sha256",password.encode(),bytes.fromhex(row['salt']),240000).hex()
    return row['email'] if hmac.compare_digest(got,row['password_hash']) else None
