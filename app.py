import os
import datetime
import markdown
from flask import Flask, render_template, request, jsonify, session
from openai import OpenAI
from pinecone import Pinecone
from anthropic import Anthropic
from dotenv import load_dotenv
from functools import wraps
from werkzeug.security import generate_password_hash, check_password_hash

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'test-secret-key-12345')

openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pinecone_client = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))

PINECONE_INDEX = 'labcast'
NAMESPACE = 'labcast'
CLAUDE_MODEL = 'claude-sonnet-4-5'
SIMILARITY_THRESHOLD = 0.30

pinecone_index = pinecone_client.Index(PINECONE_INDEX)
PASSWORD_HASH = generate_password_hash(os.getenv('APP_PASSWORD', 'test123'))

GREETINGS = {'hi', 'hello', 'hey', 'good morning', 'good afternoon',
             'good evening', 'howdy', 'yo', 'hiya'}
FAREWELLS = {'bye', 'goodbye', 'see you', 'thanks', 'thank you',
             'take care', 'cheers'}


def require_password(f):
    @wraps(f)
    def decorated_function(*args, **kwargs):
        if not session.get('authenticated'):
            return jsonify({'error': 'Unauthorized'}), 401
        return f(*args, **kwargs)
    return decorated_function


@app.route('/')
def index():
    if session.get('authenticated'):
        return render_template('chat.html')
    return render_template('login.html')


@app.route('/login', methods=['POST'])
def login():
    data = request.json
    password = data.get('password', '')
    if password and check_password_hash(PASSWORD_HASH, password):
        session['authenticated'] = True
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': 'Invalid password'}), 401


@app.route('/logout', methods=['POST'])
def logout():
    session.clear()
    return jsonify({'success': True})


@app.route('/chat', methods=['POST'])
@require_password
def chat():
    try:
        data = request.json
        user_message = data.get('message', '').strip()
        if not user_message:
            return jsonify({'error': 'Empty message'}), 400

        # Greeting and farewell handling, before any API calls.
        # Exact match on the whole message, not substring — otherwise
        # "what is HIgh performance liquid chromatography" matches "hi".
        cleaned = user_message.lower().strip(' .,!?')

        if cleaned in GREETINGS:
            hour = datetime.datetime.now().hour
            if hour < 12:
                reply = "Good morning. What would you like to know about medical laboratory science?"
            elif hour < 18:
                reply = "Good afternoon. What lab science questions do you have?"
            else:
                reply = "Good evening. What would you like to explore?"
            return jsonify({'message': markdown.markdown(reply), 'sources': []})

        if cleaned in FAREWELLS:
            reply = "Thanks for chatting. Come back anytime with questions about lab science."
            return jsonify({'message': markdown.markdown(reply), 'sources': []})

        question_embedding = openai_client.embeddings.create(
            model="text-embedding-3-small",
            input=user_message
        ).data[0].embedding

        search_results = pinecone_index.query(
            vector=question_embedding,
            top_k=5,
            namespace=NAMESPACE,
            include_metadata=True
        )

        context_chunks = []
        for match in search_results.get('matches', []):
            if match.get('score', 0) < SIMILARITY_THRESHOLD:
                continue
            metadata = match.get('metadata', {})
            chunk_text = metadata.get('text', '')
            if chunk_text:
                context_chunks.append({
                    'text': chunk_text,
                    'episode': metadata.get('episode_title', 'Unknown'),
                    'score': match.get('score', 0)
                })

        if not context_chunks:
            reply = "I don't have information about this in the LabCast episodes."
            return jsonify({'message': markdown.markdown(reply), 'sources': []})

        context = "\n\n".join([
            f"[{chunk['episode']}]\n{chunk['text']}"
            for chunk in context_chunks
        ])

        system_prompt = (
            "You are LabCast AI, answering questions about biomedical science and "
            "laboratory medicine using transcripts from the MedLabConvo podcast. "
            "Answer only from the provided context. If the context does not cover "
            "the question, say so plainly. Write clean explanatory prose — do not "
            "quote the transcript verbatim or refer to 'the context'. Keep answers concise."
        )

        user_prompt = (
            f"Context from LabCast episodes:\n{context}\n\n"
            f"Question: {user_message}"
        )

        response = anthropic_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )

        answer = response.content[0].text

        # De-duplicate episodes so the same title is not listed five times
        seen = set()
        sources = []
        for chunk in context_chunks:
            if chunk['episode'] not in seen:
                seen.add(chunk['episode'])
                sources.append({'episode': chunk['episode']})

        return jsonify({
            'message': markdown.markdown(answer),
            'sources': sources
        })

    except Exception as e:
        print(f"Error in /chat: {e}")
        return jsonify({'error': str(e)}), 500


@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})


if __name__ == '__main__':
    app.run(debug=True, port=5001)