import os
import re
import json
import secrets
import sqlite3
from datetime import datetime, timedelta
from functools import wraps

from dotenv import load_dotenv
load_dotenv()

import markdown
from anthropic import Anthropic
from flask import Flask, render_template, render_template_string, request, session, redirect, jsonify
from openai import OpenAI
from pinecone import Pinecone
from werkzeug.security import generate_password_hash, check_password_hash

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'test-secret-key-12345')

# ---------- settings ----------

def env_int(name, default):
    try:
        return int(os.getenv(name, default))
    except ValueError:
        return default

# Everything a new client might change is a Railway variable, so a new deployment needs no code changes.
# See CLIENT_SETUP.md for the full list.
APP_NAME = os.getenv('APP_NAME', 'LabCast AI')
APP_TAGLINE = os.getenv('APP_TAGLINE', 'Answers from MedLabConvo episode transcripts')
BRAND_COLOUR = os.getenv('BRAND_COLOUR', '#3498db')
WELCOME_TITLE = os.getenv('WELCOME_TITLE', 'Ask about the MedLabConvo episodes')
WELCOME_TEXT = os.getenv('WELCOME_TEXT', 'Lab careers, internships, quality management, diagnostics and more. Try one of these:')
SUGGESTED_QUESTIONS = [q.strip() for q in os.getenv(
    'SUGGESTED_QUESTIONS',
    'What makes a good medical laboratory scientist?|'
    'How are lab interns exploited, and what can change?|'
    'What is point-of-care testing and when is it useful?|'
    'Why do genotype test results sometimes disagree?').split('|') if q.strip()]
PINECONE_INDEX = os.getenv('PINECONE_INDEX', 'labcast')
NAMESPACE = os.getenv('PINECONE_NAMESPACE', 'labcast')
DATA_CONTROLLER = os.getenv('DATA_CONTROLLER', 'Trivesfere CIC')
CONTACT_EMAIL = os.getenv('CONTACT_EMAIL', '')

# Spending protection: messages per day (greetings are always answered but still count)
DAILY_LIMIT_USER = env_int('DAILY_LIMIT_USER', 30)
DAILY_LIMIT_GUEST = env_int('DAILY_LIMIT_GUEST', 10)
DAILY_LIMIT_TOTAL = env_int('DAILY_LIMIT_TOTAL', 300)

# Data retention: chats older than this are deleted automatically; idle guest accounts sooner
RETENTION_DAYS = env_int('RETENTION_DAYS', 365)
GUEST_RETENTION_DAYS = env_int('GUEST_RETENTION_DAYS', 30)

CLAUDE_MODEL = os.getenv('CLAUDE_MODEL', 'claude-haiku-4-5-20251001')
EMBED_MODEL = 'text-embedding-3-small'
TOP_K = 5
SIMILARITY_THRESHOLD = 0.30   # same cutoff Medics in Tech uses
HISTORY_TURNS = 3             # previous question/answer pairs sent with each new question

# Put DB_PATH on a Railway volume (e.g. /data/conversations.db) so accounts survive redeploys
DB_FILE = os.getenv('DB_PATH', 'conversations.db')
# Comma separated usernames allowed to open /insights
ADMIN_USERNAMES = {u.strip().lower() for u in os.getenv('ADMIN_USERNAMES', '').split(',') if u.strip()}

# Episode title (as stored in Pinecone) -> YouTube link on the MedLabConvo channel
EPISODE_LINKS = {
    '21st Century Biomedical Science Conference 2024: Day 1': 'https://www.youtube.com/watch?v=IGis9u4EVKE',
    '21st Century Biomedical Science Conference 2024: Day 2': 'https://www.youtube.com/watch?v=3n3xb-z7DhE',
    'Addressing Genotype Testing Inconsistencies': 'https://www.youtube.com/watch?v=Ev65tkqLz8o',
    'Advances in Prenatal and Neonatal Diagnostics': 'https://www.youtube.com/watch?v=l10d4rwFuME',
    'Beyond The Lab Coat': 'https://www.youtube.com/watch?v=bNS0cnD6Jmw',
    "CERTIFICATE OR COMPETENCE? 'What really makes you a Good med lab Scientist'": 'https://www.youtube.com/watch?v=RUaJ-udL0nY',
    'Carryovers Dont Define You': 'https://www.youtube.com/watch?v=43AHyhjl2Oo',
    'From Students to Senior Scientist': 'https://www.youtube.com/watch?v=0zgFPomliek',
    'Improving Diagnostics With Point-of-Care Testing (with Timestamps)': 'https://www.youtube.com/watch?v=ZM8TZlUIDig',
    'Infectious Disease Outbreaks: The Role of Medical Laboratory Scientists in Disease Preparedness': 'https://www.youtube.com/watch?v=UD6Vu8jE2T0',
    'Interns or Instruments? The Hidden Exploitation in Medical Labs': 'https://www.youtube.com/watch?v=OzNiWmBz65U',
}

LIST_ITEM = re.compile(r"^(\s*)([-*+]|\d+\.)\s")

def fix_lists(text):
    """Markdown needs a blank line before a list and 4-space nesting; Claude often gives neither."""
    out = []
    for line in text.split("\n"):
        match = LIST_ITEM.match(line)
        if match:
            indent = len(match.group(1).expandtabs(4))
            if 0 < indent < 4:
                line = "    " + line.lstrip()
            if out and out[-1].strip() and not LIST_ITEM.match(out[-1]):
                out.append("")
        out.append(line)
    return "\n".join(out)

def display_title(title):
    return title.replace(' (with Timestamps)', '')

DEFAULT_SYSTEM_PROMPT = """You are LabCast AI, an assistant for the MedLabConvo podcast about biomedical science and medical laboratory practice.

How to answer:
- Base your answer on the episode excerpts provided. Say which episode a point comes from when it helps.
- If the excerpts do not cover part of the question, you may add brief, widely accepted general knowledge, but label it clearly, for example: "This isn't covered in the episodes, but generally...". Never invent what a speaker said.
- The excerpts come from automatic captions, so they contain misheard words and garbled names. Silently correct obvious mishearings (for example "quarry" that clearly means "quackery"). If a name looks garbled, do not repeat it; say "one speaker" or "a panellist" instead.
- Use the earlier conversation to understand follow-up questions such as "why" or "tell me more".
- Keep answers concise and well structured. Use markdown, with nested bullets where items belong under a heading.
- Do not give personal medical diagnosis or treatment advice.
- Do not list sources yourself; the interface shows them."""
SYSTEM_PROMPT = os.getenv('SYSTEM_PROMPT', DEFAULT_SYSTEM_PROMPT)

FALLBACK = os.getenv('FALLBACK_MESSAGE') or ("I couldn't find anything on that in the MedLabConvo episodes I have. "
            "Try asking about lab careers, internships, quality management, point-of-care testing, "
            "genotype testing, prenatal diagnostics or disease outbreaks.")

GREETING_MESSAGE = os.getenv('GREETING_MESSAGE', "Hi there! I answer questions about biomedical science and "
                             "laboratory medicine from MedLabConvo episodes. What would you like to know?")

FRIENDLY_ERROR = "Sorry, I couldn't answer that just now. Please try again in a moment."

GREETINGS = {'hi', 'hello', 'hey', 'greetings', 'howdy', 'good morning', 'good afternoon', 'good evening'}
FAREWELLS = {'bye', 'goodbye', 'farewell', 'see you', 'take care', 'thanks', 'thank you'}

# ---------- API clients (created on first use so a slow API never blocks startup) ----------

clients = {}

def get_clients():
    if not clients:
        clients['anthropic'] = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
        clients['openai'] = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
        clients['index'] = Pinecone(api_key=os.getenv('PINECONE_API_KEY')).Index(PINECONE_INDEX)
    return clients

# ---------- database ----------

def db():
    conn = sqlite3.connect(DB_FILE)
    conn.row_factory = sqlite3.Row
    return conn

def now():
    return datetime.now().strftime('%Y-%m-%d %H:%M')

def init_db():
    folder = os.path.dirname(DB_FILE)
    if folder:
        os.makedirs(folder, exist_ok=True)
    with db() as conn:
        conn.executescript('''
        CREATE TABLE IF NOT EXISTS users (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS conversations (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            user_id INTEGER NOT NULL,
            title TEXT NOT NULL,
            created_at TEXT NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users(id)
        );
        CREATE TABLE IF NOT EXISTS messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            conversation_id INTEGER NOT NULL,
            question TEXT NOT NULL,
            answer TEXT NOT NULL,
            sources TEXT,
            FOREIGN KEY (conversation_id) REFERENCES conversations(id)
        );
        CREATE TABLE IF NOT EXISTS feedback (
            message_id INTEGER PRIMARY KEY,
            user_id INTEGER NOT NULL,
            rating INTEGER NOT NULL,
            created_at TEXT NOT NULL
        );
        ''')
        columns = [row['name'] for row in conn.execute('PRAGMA table_info(messages)')]
        if 'created_at' not in columns:
            conn.execute('ALTER TABLE messages ADD COLUMN created_at TEXT')

def get_user_id(username):
    with db() as conn:
        row = conn.execute('SELECT id FROM users WHERE username = ?', (username,)).fetchone()
    return row['id'] if row else None

def verify_user(username, password):
    with db() as conn:
        row = conn.execute('SELECT password_hash FROM users WHERE username = ?', (username,)).fetchone()
    return bool(row) and check_password_hash(row['password_hash'], password)

def create_user(username, password):
    try:
        with db() as conn:
            conn.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)',
                         (username, generate_password_hash(password)))
        return True
    except sqlite3.IntegrityError:
        return False

def create_conversation(user_id, title):
    with db() as conn:
        cursor = conn.execute('INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?)',
                              (user_id, title, now()))
        return cursor.lastrowid

def save_message(conversation_id, question, answer, sources):
    with db() as conn:
        cursor = conn.execute(
            'INSERT INTO messages (conversation_id, question, answer, sources, created_at) VALUES (?, ?, ?, ?, ?)',
            (conversation_id, question, answer, json.dumps(sources or []), now()))
        return cursor.lastrowid

def get_history(user_id, limit=50):
    with db() as conn:
        rows = conn.execute('''SELECT id, title, created_at FROM conversations
                               WHERE user_id = ? ORDER BY id DESC LIMIT ?''', (user_id, limit)).fetchall()
    return [(r['id'], r['title'], r['created_at']) for r in rows]

def get_conversation(conversation_id):
    with db() as conn:
        rows = conn.execute('''SELECT m.id, m.question, m.answer, m.sources, f.rating
                               FROM messages m LEFT JOIN feedback f ON f.message_id = m.id
                               WHERE m.conversation_id = ? ORDER BY m.id ASC''', (conversation_id,)).fetchall()
    return [{
        'id': r['id'],
        'question': r['question'],
        'answer': r['answer'],
        'sources': json.loads(r['sources']) if r['sources'] else [],
        'rating': r['rating'],
    } for r in rows]

def recent_turns(conversation_id, limit=HISTORY_TURNS):
    """Last few question/answer pairs as plain text, oldest first."""
    if not conversation_id:
        return []
    with db() as conn:
        rows = conn.execute('''SELECT question, answer FROM messages WHERE conversation_id = ?
                               ORDER BY id DESC LIMIT ?''', (conversation_id, limit)).fetchall()
    turns = []
    for r in reversed(rows):
        plain = re.sub(r'<[^>]+>', '', r['answer'] or '').strip()
        if plain and not plain.startswith('Error'):
            turns.append((r['question'], plain[:1500]))
    return turns

def verify_conversation_ownership(conversation_id, user_id):
    with db() as conn:
        row = conn.execute('SELECT user_id FROM conversations WHERE id = ?', (conversation_id,)).fetchone()
    return bool(row) and row['user_id'] == user_id

def is_guest_name(username):
    return (username or '').lower().startswith('guest-')

def delete_user_data(conn, user_id, delete_account):
    """Remove a user's chats, messages and ratings, and optionally the account itself."""
    conn.execute('''DELETE FROM feedback WHERE user_id = ? OR message_id IN (
                        SELECT m.id FROM messages m JOIN conversations c ON c.id = m.conversation_id
                        WHERE c.user_id = ?)''', (user_id, user_id))
    conn.execute('DELETE FROM messages WHERE conversation_id IN (SELECT id FROM conversations WHERE user_id = ?)',
                 (user_id,))
    conn.execute('DELETE FROM conversations WHERE user_id = ?', (user_id,))
    if delete_account:
        conn.execute('DELETE FROM users WHERE id = ?', (user_id,))

def purge_old_data():
    """Apply the retention policy: old chats go, and idle guest accounts go with all their data."""
    chat_cutoff = (datetime.now() - timedelta(days=RETENTION_DAYS)).strftime('%Y-%m-%d %H:%M')
    guest_cutoff = (datetime.now() - timedelta(days=GUEST_RETENTION_DAYS)).strftime('%Y-%m-%d %H:%M')
    with db() as conn:
        old = [r['id'] for r in conn.execute('SELECT id FROM conversations WHERE created_at < ?', (chat_cutoff,))]
        for conv_id in old:
            conn.execute('DELETE FROM feedback WHERE message_id IN (SELECT id FROM messages WHERE conversation_id = ?)',
                         (conv_id,))
            conn.execute('DELETE FROM messages WHERE conversation_id = ?', (conv_id,))
            conn.execute('DELETE FROM conversations WHERE id = ?', (conv_id,))
        guests = conn.execute("""SELECT u.id FROM users u WHERE u.username LIKE 'guest-%'
                                 AND u.created_at < ?
                                 AND NOT EXISTS (SELECT 1 FROM conversations c
                                                 WHERE c.user_id = u.id AND c.created_at >= ?)""",
                              (guest_cutoff, guest_cutoff)).fetchall()
        for row in guests:
            delete_user_data(conn, row['id'], delete_account=True)

last_purge = {'at': None}

def purge_if_due():
    if not last_purge['at'] or datetime.now() - last_purge['at'] > timedelta(hours=6):
        last_purge['at'] = datetime.now()
        try:
            purge_old_data()
        except Exception as e:
            app.logger.exception('purge failed: %s', e)

def questions_today(user_id=None):
    start = datetime.now().strftime('%Y-%m-%d') + ' 00:00'
    with db() as conn:
        if user_id is None:
            return conn.execute('SELECT COUNT(*) FROM messages WHERE created_at >= ?', (start,)).fetchone()[0]
        return conn.execute('''SELECT COUNT(*) FROM messages m JOIN conversations c ON c.id = m.conversation_id
                               WHERE c.user_id = ? AND m.created_at >= ?''', (user_id, start)).fetchone()[0]

def limit_message(user_id, username):
    """Return a message if this question would go over a daily limit, otherwise None."""
    if questions_today() >= DAILY_LIMIT_TOTAL:
        return ('Lots of people are using ' + APP_NAME + ' today and it has reached its daily limit. '
                'Please come back tomorrow.')
    if is_guest_name(username):
        if questions_today(user_id) >= DAILY_LIMIT_GUEST:
            return ("You've reached the guest limit of " + str(DAILY_LIMIT_GUEST) + ' questions today. '
                    '<a href="/signup">Create a free account</a> for more, or come back tomorrow.')
    elif questions_today(user_id) >= DAILY_LIMIT_USER:
        return ("You've reached today's limit of " + str(DAILY_LIMIT_USER) + ' questions. '
                'Please come back tomorrow.')
    return None

init_db()
purge_if_due()

@app.before_request
def scheduled_purge():
    purge_if_due()

@app.context_processor
def inject_brand():
    return {'brand': {
        'name': APP_NAME, 'tagline': APP_TAGLINE, 'colour': BRAND_COLOUR,
        'welcome_title': WELCOME_TITLE, 'welcome_text': WELCOME_TEXT,
        'suggestions': SUGGESTED_QUESTIONS, 'controller': DATA_CONTROLLER,
        'contact': CONTACT_EMAIL, 'retention_days': RETENTION_DAYS,
        'guest_retention_days': GUEST_RETENTION_DAYS,
    }}

# ---------- auth ----------

def require_login(f):
    @wraps(f)
    def decorated(*args, **kwargs):
        if 'username' not in session:
            if request.path.startswith(('/chat_api', '/feedback', '/get_history', '/conversation', '/new_chat')):
                return jsonify({'error': 'Please log in again.'}), 401
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated

def start_session(username):
    session.clear()
    session['username'] = username
    session['conversation_id'] = None

@app.route('/')
def home():
    return redirect('/chat' if 'username' in session else '/login')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            return render_template('login.html', error='Username and password required')
        if verify_user(username, password):
            start_session(username)
            return redirect('/chat')
        return render_template('login.html', error='Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        confirm = request.form.get('confirm_password', '').strip()
        if not username or not password or not confirm:
            return render_template('signup.html', error='All fields required')
        if is_guest_name(username):
            return render_template('signup.html', error='Please choose a different username')
        if password != confirm:
            return render_template('signup.html', error='Passwords do not match')
        if len(password) < 6:
            return render_template('signup.html', error='Password must be at least 6 characters')
        if create_user(username, password):
            start_session(username)
            return redirect('/chat')
        return render_template('signup.html', error='Username already exists')
    return render_template('signup.html')

@app.route('/guest', methods=['GET', 'POST'])
def guest():
    """Try the app without an account. A throwaway user is created for this browser."""
    username = 'guest-' + secrets.token_hex(4)
    create_user(username, secrets.token_urlsafe(24))
    start_session(username)
    session['guest'] = True
    return redirect('/chat')

@app.route('/logout', methods=['GET', 'POST'])
def logout():
    session.clear()
    return redirect('/login')

# ---------- account and privacy ----------

@app.route('/privacy')
def privacy():
    return render_template('privacy.html', logged_in='username' in session,
                           deleted=request.args.get('deleted') == '1')

@app.route('/account')
@require_login
def account():
    return render_template('account.html', username=session.get('username'),
                           is_guest=is_guest_name(session.get('username')),
                           message=request.args.get('message', ''), error=request.args.get('error', ''))

@app.route('/account/password', methods=['POST'])
@require_login
def change_password():
    username = session.get('username')
    if is_guest_name(username):
        return redirect('/account')
    current = request.form.get('current_password', '')
    new = request.form.get('new_password', '')
    confirm = request.form.get('confirm_password', '')
    if not verify_user(username, current):
        return redirect('/account?error=Your+current+password+is+not+right')
    if len(new) < 6:
        return redirect('/account?error=New+password+must+be+at+least+6+characters')
    if new != confirm:
        return redirect('/account?error=New+passwords+do+not+match')
    with db() as conn:
        conn.execute('UPDATE users SET password_hash = ? WHERE username = ?', (generate_password_hash(new), username))
    return redirect('/account?message=Password+changed')

@app.route('/account/delete', methods=['POST'])
@require_login
def delete_account():
    user_id = get_user_id(session.get('username'))
    if user_id:
        with db() as conn:
            delete_user_data(conn, user_id, delete_account=True)
    session.clear()
    return redirect('/privacy?deleted=1')

# ---------- pages ----------

@app.route('/chat')
@require_login
def chat():
    username = session.get('username')
    user_id = get_user_id(username)
    if not user_id:
        session.clear()
        return redirect('/login')
    return render_template('chat.html', username=username, history=get_history(user_id),
                           is_guest=session.get('guest', False))

@app.route('/get_history')
@require_login
def get_history_json():
    user_id = get_user_id(session.get('username'))
    history = get_history(user_id) if user_id else []
    return jsonify({'history': [{'id': h[0], 'title': h[1], 'created_at': h[2]} for h in history]})

@app.route('/conversation/<int:conversation_id>')
@require_login
def load_conversation(conversation_id):
    user_id = get_user_id(session.get('username'))
    if not verify_conversation_ownership(conversation_id, user_id):
        return jsonify({'error': 'Unauthorized'}), 403
    session['conversation_id'] = conversation_id
    return jsonify({'messages': get_conversation(conversation_id)})

@app.route('/new_chat', methods=['POST'])
@require_login
def new_chat():
    session['conversation_id'] = None
    return jsonify({'status': 'ok'})

# ---------- chat ----------

def current_conversation(user_id, first_message):
    conv_id = session.get('conversation_id')
    if not conv_id or not verify_conversation_ownership(conv_id, user_id):
        conv_id = create_conversation(user_id, first_message[:50])
        session['conversation_id'] = conv_id
    return conv_id

@app.route('/chat_api', methods=['POST'])
@require_login
def chat_api():
    user_id = get_user_id(session.get('username'))
    if not user_id:
        return jsonify({'error': 'Please log in again.'}), 401

    user_message = ((request.json or {}).get('message') or '').strip()
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400

    normalised = re.sub(r'[^\w\s]', '', user_message.lower()).strip()

    if normalised in GREETINGS or normalised in FAREWELLS:
        if normalised in GREETINGS:
            response = GREETING_MESSAGE
        else:
            response = "You're welcome. Come back any time you have more questions about the lab."
        conv_id = current_conversation(user_id, user_message)
        message_id = save_message(conv_id, user_message, response, [])
        return jsonify({'message': response, 'sources': [], 'message_id': message_id})

    over_limit = limit_message(user_id, session.get('username'))
    if over_limit:
        return jsonify({'message': over_limit, 'sources': [], 'limit': True}), 429

    conv_id = session.get('conversation_id')
    turns = recent_turns(conv_id) if conv_id and verify_conversation_ownership(conv_id, user_id) else []

    try:
        c = get_clients()

        # Short follow-ups ("why?", "tell me more") are searched together with the previous question
        search_text = user_message
        if turns and len(user_message.split()) <= 8:
            search_text = turns[-1][0] + ' ' + user_message

        embedding = c['openai'].embeddings.create(model=EMBED_MODEL, input=search_text).data[0].embedding
        results = c['index'].query(vector=embedding, top_k=TOP_K, namespace=NAMESPACE, include_metadata=True)
        matches = [m for m in (results['matches'] or []) if m['score'] >= SIMILARITY_THRESHOLD]

        conv_id = current_conversation(user_id, user_message)

        if not matches:
            message_id = save_message(conv_id, user_message, FALLBACK, [])
            return jsonify({'message': FALLBACK, 'sources': [], 'message_id': message_id})

        context = '\n\n'.join(
            f"Episode: {display_title(m['metadata'].get('episode_title', 'Unknown'))}\n{m['metadata'].get('text', '')}"
            for m in matches)

        messages = []
        for question, answer in turns:
            messages.append({'role': 'user', 'content': question})
            messages.append({'role': 'assistant', 'content': answer})
        messages.append({'role': 'user',
                         'content': f"Excerpts from the episodes:\n\n{context}\n\nQuestion: {user_message}"})

        response_obj = c['anthropic'].messages.create(
            model=CLAUDE_MODEL, max_tokens=1000, system=SYSTEM_PROMPT, messages=messages)
        answer_html = markdown.markdown(fix_lists(response_obj.content[0].text), extensions=['sane_lists'])

        sources, seen = [], set()
        for m in matches:
            title = m['metadata'].get('episode_title', 'Unknown')
            if title not in seen:
                seen.add(title)
                sources.append({'episode': display_title(title), 'link': EPISODE_LINKS.get(title)})

        message_id = save_message(conv_id, user_message, answer_html, sources)
        return jsonify({'message': answer_html, 'sources': sources, 'message_id': message_id})

    except Exception as e:
        # Full detail goes to the Railway logs; users see a friendly message
        app.logger.exception('chat_api failed: %s', e)
        return jsonify({'message': FRIENDLY_ERROR, 'sources': [], 'retry': True}), 500

# ---------- feedback and insights ----------

@app.route('/feedback', methods=['POST'])
@require_login
def feedback():
    user_id = get_user_id(session.get('username'))
    data = request.json or {}
    message_id = data.get('message_id')
    rating = data.get('rating')
    if rating not in (1, -1) or not isinstance(message_id, int):
        return jsonify({'error': 'Bad request'}), 400
    with db() as conn:
        owner = conn.execute('''SELECT c.user_id FROM messages m JOIN conversations c ON c.id = m.conversation_id
                                WHERE m.id = ?''', (message_id,)).fetchone()
        if not owner or owner['user_id'] != user_id:
            return jsonify({'error': 'Not found'}), 404
        conn.execute('INSERT OR REPLACE INTO feedback (message_id, user_id, rating, created_at) VALUES (?, ?, ?, ?)',
                     (message_id, user_id, rating, now()))
    return jsonify({'status': 'ok'})

INSIGHTS_PAGE = '''<!DOCTYPE html><html><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>{{ brand.name }} insights</title>
<style>body{font-family:-apple-system,sans-serif;margin:24px;color:#2c3e50}table{border-collapse:collapse;width:100%}
td,th{border-bottom:1px solid #ddd;padding:8px;text-align:left;font-size:14px;vertical-align:top}
.stats span{display:inline-block;margin-right:24px;font-size:15px}</style></head><body>
<h1>{{ brand.name }} insights</h1>
<p class="stats"><span>Users: <b>{{ users }}</b></span><span>Guests: <b>{{ guests }}</b></span>
<span>Questions: <b>{{ questions }}</b></span><span>Today: <b>{{ today }}</b></span><span>👍 <b>{{ ups }}</b></span><span>👎 <b>{{ downs }}</b></span></p>
<p><a href="/chat">Back to chat</a></p>
<form method="POST" action="/insights/reset" style="margin:16px 0">
<label>Reset a user's password: <input name="username" placeholder="username" required></label>
<button type="submit">Reset</button></form>
{% if reset_user %}<p style="background:#fef9e7;padding:10px">Temporary password for <b>{{ reset_user }}</b>:
<code>{{ reset_password }}</code>. Send it to them privately; they can change it under Account.</p>{% endif %}
{% if reset_error %}<p style="color:#c0392b">{{ reset_error }}</p>{% endif %}
<table><tr><th>When</th><th>User</th><th>Question</th><th>Rating</th></tr>
{% for r in rows %}<tr><td>{{ r.created_at or "" }}</td><td>{{ r.username }}</td><td>{{ r.question }}</td>
<td>{{ "👍" if r.rating == 1 else ("👎" if r.rating == -1 else "") }}</td></tr>{% endfor %}</table></body></html>'''

def is_admin():
    return session.get('username', '').lower() in ADMIN_USERNAMES

@app.route('/insights/reset', methods=['POST'])
@require_login
def insights_reset():
    if not is_admin():
        return redirect('/chat')
    username = request.form.get('username', '').strip()
    if not get_user_id(username) or is_guest_name(username):
        return insights(reset_error='No account called ' + username)
    temporary = secrets.token_urlsafe(8)
    with db() as conn:
        conn.execute('UPDATE users SET password_hash = ? WHERE username = ?',
                     (generate_password_hash(temporary), username))
    return insights(reset_user=username, reset_password=temporary)

@app.route('/insights')
@require_login
def insights(reset_user=None, reset_password=None, reset_error=None):
    if not is_admin():
        return redirect('/chat')
    with db() as conn:
        rows = conn.execute('''SELECT m.created_at, u.username, m.question, f.rating
                               FROM messages m JOIN conversations c ON c.id = m.conversation_id
                               JOIN users u ON u.id = c.user_id
                               LEFT JOIN feedback f ON f.message_id = m.id
                               ORDER BY m.id DESC LIMIT 300''').fetchall()
        users = conn.execute("SELECT COUNT(*) FROM users WHERE username NOT LIKE 'guest-%'").fetchone()[0]
        guests = conn.execute("SELECT COUNT(*) FROM users WHERE username LIKE 'guest-%'").fetchone()[0]
        questions = conn.execute('SELECT COUNT(*) FROM messages').fetchone()[0]
        ups = conn.execute('SELECT COUNT(*) FROM feedback WHERE rating = 1').fetchone()[0]
        downs = conn.execute('SELECT COUNT(*) FROM feedback WHERE rating = -1').fetchone()[0]
    return render_template_string(INSIGHTS_PAGE, rows=rows, users=users, guests=guests,
                                  questions=questions, today=questions_today(), ups=ups, downs=downs,
                                  reset_user=reset_user, reset_password=reset_password, reset_error=reset_error)

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'}), 200

if __name__ == '__main__':
    app.run(debug=True, port=5001, host='0.0.0.0')
