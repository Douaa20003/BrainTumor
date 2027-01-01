# Security notes

## Measures in this prototype

- SQLite statements use bound parameters. Passwords use bcrypt (12 rounds); legacy PBKDF2 hashes are upgraded after a successful login.
- Login failures are throttled with a temporary 15 minute lock. Server side sessions expire after eight hours by default and can be revoked.
- Role checks are available in the auth service; administrator user management is limited to accounts with the `admin` role.
- Model files are loaded only from project model directories. TCGA model loads are cached and predictions report artifact SHA256 and installed library versions.
- The assistant has a fixed research scope, a message length limit, and does not log message text.

## Known limits

- The Streamlit deployment must use TLS and a private, access-controlled SQLite file. Session tokens are held in Streamlit server session state.
- Existing phone and CIN values are still stored as plaintext; configure encrypted storage before collecting real personal data. The current database has no encryption key setting.
- Uploaded inputs are not persisted by the analysis screen, but upload type validation does not yet inspect magic bytes or impose a project-specific size limit.
- IDH/MGMT/grade TCGA artifacts exist. IRM checkpoints exist, but their inference architectures/preprocessing are not shipped. Do not use those checkpoints directly until that training contract is restored.
- Fusion exports lack an aligned sample manifest and cannot currently produce reproducible multimodal predictions.
- No operational deployment should treat this research prototype as a medical device or clinical diagnostic system.
