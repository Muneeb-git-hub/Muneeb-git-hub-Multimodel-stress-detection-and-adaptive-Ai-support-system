import sqlite3
import os
import datetime
import hashlib
import logging

logger = logging.getLogger(__name__)

BASE_DIR = os.path.dirname(os.path.abspath(__file__))
WORKSPACE_DIR = os.path.dirname(BASE_DIR)
MODELS_DIR = os.environ.get("MODELS_DIR", os.path.join(WORKSPACE_DIR, "models"))
DB_PATH = os.getenv("AUTH_DB_PATH", os.path.join(MODELS_DIR, "stressiq.db"))

def _get_connection():
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)
    return sqlite3.connect(DB_PATH, check_same_thread=False)

def init_db():
    conn = _get_connection()
    c = conn.cursor()
    # Users table
    c.execute('''
        CREATE TABLE IF NOT EXISTS users (
            email TEXT PRIMARY KEY,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        )
    ''')
    # Chat history table
    c.execute('''
        CREATE TABLE IF NOT EXISTS chat_history (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT NOT NULL,
            role TEXT NOT NULL,
            content TEXT NOT NULL,
            timestamp TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(email) REFERENCES users(email)
        )
    ''')
    conn.commit()
    conn.close()
    logger.info("Auth DB initialized.")

def hash_password(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def register_user(email: str, password: str) -> bool:
    conn = _get_connection()
    c = conn.cursor()
    try:
        c.execute("INSERT INTO users (email, password_hash) VALUES (?, ?)", (email, hash_password(password)))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def authenticate_user(email: str, password: str) -> bool:
    conn = _get_connection()
    c = conn.cursor()
    c.execute("SELECT password_hash FROM users WHERE email = ?", (email,))
    row = c.fetchone()
    conn.close()
    if row and row[0] == hash_password(password):
        return True
    return False

def save_chat_message(email: str, role: str, content: str):
    conn = _get_connection()
    c = conn.cursor()
    c.execute("INSERT INTO chat_history (email, role, content) VALUES (?, ?, ?)", (email, role, content))
    conn.commit()
    conn.close()

def get_chat_history(email: str) -> list:
    conn = _get_connection()
    c = conn.cursor()
    c.execute("SELECT role, content, timestamp FROM chat_history WHERE email = ? ORDER BY timestamp ASC", (email,))
    rows = c.fetchall()
    conn.close()
    return [{"role": r[0], "content": r[1], "timestamp": r[2]} for r in rows]

def cleanup_old_data():
    """Deletes chat history older than 7 days"""
    seven_days_ago = (datetime.datetime.now() - datetime.timedelta(days=7)).strftime('%Y-%m-%d %H:%M:%S')
    conn = _get_connection()
    c = conn.cursor()
    c.execute("DELETE FROM chat_history WHERE timestamp < ?", (seven_days_ago,))
    deleted_rows = c.rowcount
    conn.commit()
    conn.close()
    logger.info(f"Cleaned up {deleted_rows} old chat messages.")
