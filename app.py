import os
from dotenv import load_dotenv
load_dotenv()

from flask import Flask, render_template, request, session, redirect, jsonify
from anthropic import Anthropic
from pinecone import Pinecone
from openai import OpenAI
import sqlite3
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from datetime import datetime
import markdown
import json

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'test-secret-key-12345')

# API clients
anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))
openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pc = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
pinecone_index = pc.Index('labcast')

# Database setup
DB_FILE = 'conversations.db'

def init_db():
    """Initialize database tables."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT UNIQUE NOT NULL,
    password_hash TEXT NOT NULL,
    created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS conversations (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL,
    title TEXT NOT NULL,
    created_at TEXT NOT NULL,
    FOREIGN KEY (user_id) REFERENCES users(id)
    )''')
    c.execute('''CREATE TABLE IF NOT EXISTS messages (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    conversation_id INTEGER NOT NULL,
    question TEXT NOT NULL,
    answer TEXT NOT NULL,
    sources TEXT,
    FOREIGN KEY (conversation_id) REFERENCES conversations(id)
    )''')
    conn.commit()
    conn.close()

def get_user_id(username):
    """Get user ID by username."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('SELECT id FROM users WHERE username = ?', (username,))
    result = c.fetchone()
    conn.close()
    return result[0] if result else None

def verify_user(username, password):
    """Verify username and password."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('SELECT password_hash FROM users WHERE username = ?', (username,))
    result = c.fetchone()
    conn.close()
    if result:
        return check_password_hash(result[0], password)
    return False

def create_user(username, password):
    """Create a new user."""
    try:
        conn = sqlite3.connect(DB_FILE)
        c = conn.cursor()
        hashed = generate_password_hash(password)
        c.execute('INSERT INTO users (username, password_hash) VALUES (?, ?)', (username, hashed))
        conn.commit()
        conn.close()
        return True
    except sqlite3.IntegrityError:
        return False

def create_conversation(user_id, title):
    """Create a new conversation."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    created_at = datetime.now().strftime('%Y-%m-%d %H:%M')
    c.execute('INSERT INTO conversations (user_id, title, created_at) VALUES (?, ?, ?)',
        (user_id, title, created_at))
    conn.commit()
    conv_id = c.lastrowid
    conn.close()
    return conv_id

def save_message(conversation_id, question, answer, sources):
    """Save a message to a conversation."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    sources_json = json.dumps(sources) if sources else '[]'
    c.execute('INSERT INTO messages (conversation_id, question, answer, sources) VALUES (?, ?, ?, ?)',
        (conversation_id, question, answer, sources_json))
    conn.commit()
    conn.close()

def get_history(user_id, limit=50):
    """Get conversation history for a user."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''SELECT id, title, created_at FROM conversations 
    WHERE user_id = ? 
    ORDER BY created_at DESC LIMIT ?''', (user_id, limit))
    history = c.fetchall()
    conn.close()
    return history

def get_conversation(conversation_id):
    """Get all messages in a conversation."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('''SELECT question, answer, sources FROM messages 
    WHERE conversation_id = ? 
    ORDER BY id ASC''', (conversation_id,))
    messages = c.fetchall()
    conn.close()
    return [
        {
            'question': msg[0],
            'answer': msg[1],
            'sources': json.loads(msg[2]) if msg[2] else []
        }
        for msg in messages
    ]

def verify_conversation_ownership(conversation_id, user_id):
    """Verify that a user owns a conversation."""
    conn = sqlite3.connect(DB_FILE)
    c = conn.cursor()
    c.execute('SELECT user_id FROM conversations WHERE id = ?', (conversation_id,))
    result = c.fetchone()
    conn.close()
    return result and result[0] == user_id

def require_login(f):
    """Decorator to require login."""
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if 'username' not in session:
            return redirect('/login')
        return f(*args, **kwargs)
    return decorated_function

# Routes
@app.route('/login', methods=['GET', 'POST'])
def login():
    """Login route."""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        if not username or not password:
            return render_template('login.html', error='Username and password required')
        if verify_user(username, password):
            session['username'] = username
            session['conversation_id'] = None
            return redirect('/chat')
        else:
            return render_template('login.html', error='Invalid username or password')
    return render_template('login.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    """Signup route."""
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '').strip()
        confirm = request.form.get('confirm_password', '').strip()
        if not username or not password or not confirm:
            return render_template('signup.html', error='All fields required')
        if password != confirm:
            return render_template('signup.html', error='Passwords do not match')
        if len(password) < 6:
            return render_template('signup.html', error='Password must be at least 6 characters')
        if create_user(username, password):
            session['username'] = username
            session['conversation_id'] = None
            return redirect('/chat')
        else:
            return render_template('signup.html', error='Username already exists')
    return render_template('signup.html')

@app.route('/logout', methods=['GET', 'POST'])
def logout():
    """Logout route."""
    session.clear()
    return redirect('/login')

@app.route('/chat')
@require_login
def chat():
    """Main chat page."""
    username = session.get('username')
    user_id = get_user_id(username)
    history = get_history(user_id) if user_id else []
    return render_template('chat.html', username=username, history=history)

@app.route('/get_history')
@require_login
def get_history_json():
    """Return user's conversation history as JSON."""
    username = session.get('username')
    user_id = get_user_id(username)
    history = get_history(user_id) if user_id else []
    return jsonify({
        'history': [
            {'id': h[0], 'title': h[1], 'created_at': h[2]}
            for h in history
        ]
    })

@app.route('/conversation/<int:conversation_id>')
@require_login
def load_conversation(conversation_id):
    """Load a specific conversation."""
    username = session.get('username')
    user_id = get_user_id(username)
    if not verify_conversation_ownership(conversation_id, user_id):
        return jsonify({'error': 'Unauthorized'}), 403
    messages = get_conversation(conversation_id)
    session['conversation_id'] = conversation_id
    return jsonify({'messages': messages})

@app.route('/new_chat', methods=['POST'])
@require_login
def new_chat():
    """Clear session and start a new conversation."""
    session['conversation_id'] = None
    session.pop('current_title', None)
    return jsonify({'status': 'ok'})

@app.route('/chat_api', methods=['POST'])
@require_login
def chat_api():
    """Chat API endpoint."""
    username = session.get('username')
    user_id = get_user_id(username)
    data = request.json
    user_message = data.get('message', '').strip()
    if not user_message:
        return jsonify({'error': 'Empty message'}), 400
    
    # Greeting detection (exact whole-message match)
    greetings = {'hi', 'hello', 'hey', 'greetings', 'howdy'}
    farewells = {'bye', 'goodbye', 'farewell', 'see you', 'take care'}
    user_lower = user_message.lower()
    
    if user_lower in greetings:
        response = "Hi there! I'm here to help answer questions about biomedical science and laboratory medicine from MedLabConvo episodes. What would you like to know?"
        conv_id = session.get('conversation_id')
        if not conv_id:
            conv_id = create_conversation(user_id, user_message[:50])
            session['conversation_id'] = conv_id
        save_message(conv_id, user_message, response, [])
        return jsonify({'message': response, 'sources': []})
    
    if user_lower in farewells:
        response = "Goodbye! Feel free to come back anytime you have more questions about biomedical science or laboratory medicine."
        conv_id = session.get('conversation_id')
        if not conv_id:
            conv_id = create_conversation(user_id, user_message[:50])
            session['conversation_id'] = conv_id
        save_message(conv_id, user_message, response, [])
        return jsonify({'message': response, 'sources': []})
    
    # Get or create conversation
    conv_id = session.get('conversation_id')
    if not conv_id:
        conv_id = create_conversation(user_id, user_message[:50])
        session['conversation_id'] = conv_id
    
    # Embed and retrieve from Pinecone
    try:
        embedding = openai_client.embeddings.create(
            model='text-embedding-3-small',
            input=user_message
        ).data[0].embedding
        
        results = pinecone_index.query(
            vector=embedding,
            top_k=3,
            namespace='labcast',
            include_metadata=True
        )
        
        if not results.get('matches') or len(results['matches']) == 0:
            response = "I don't have information about that topic in my training data. Could you rephrase or ask about something else related to biomedical science or laboratory medicine?"
            save_message(conv_id, user_message, response, [])
            return jsonify({'message': response, 'sources': []})
        
        context = '\n\n'.join([
            f"Episode: {m['metadata'].get('episode_title', 'Unknown')}\n{m['metadata'].get('text', '')}"
            for m in results['matches']
        ])
        
        system_prompt = """You are LabCast AI, a knowledgeable assistant for the MedLabConvo podcast. 
Answer questions using only the provided episode transcripts. Keep answers concise and clear. 
If the context doesn't address the question, say so directly."""
        
        response_obj = anthropic_client.messages.create(
            model='claude-haiku-4-5-20251001',
            max_tokens=1000,
            system=system_prompt,
            messages=[
                {'role': 'user', 'content': f"Context from episodes:\n{context}\n\nQuestion: {user_message}"}
            ]
        )
        
        answer = response_obj.content[0].text
        answer_html = markdown.markdown(answer)
        
        # Extract unique episodes from sources
        sources = []
        seen_episodes = set()
        for m in results['matches']:
            episode = m['metadata'].get('episode_title', 'Unknown')
            if episode not in seen_episodes:
                sources.append({'episode': episode})
                seen_episodes.add(episode)
        
        save_message(conv_id, user_message, answer_html, sources)
        return jsonify({'message': answer_html, 'sources': sources})
    
    except Exception as e:
        error_response = f"<p>Error: {str(e)}</p>"
        save_message(conv_id, user_message, error_response, [])
        return jsonify({'message': error_response, 'sources': []}), 500

@app.route('/health', methods=['GET'])
def health():
    """Health check endpoint."""
    return jsonify({'status': 'ok'}), 200

init_db()

if __name__ == '__main__':
    app.run(debug=True, port=5001, host='0.0.0.0')
