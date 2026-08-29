import os
from flask import Flask, render_template, request, jsonify, session
from openai import OpenAI
from pinecone import Pinecone
from anthropic import Anthropic
from dotenv import load_dotenv
from functools import wraps

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('FLASK_SECRET_KEY', 'test-secret-key-12345')

openai_client = OpenAI(api_key=os.getenv('OPENAI_API_KEY'))
pinecone_client = Pinecone(api_key=os.getenv('PINECONE_API_KEY'))
anthropic_client = Anthropic(api_key=os.getenv('ANTHROPIC_API_KEY'))

PINECONE_INDEX = 'labcast'
NAMESPACE = 'labcast'
CLAUDE_MODEL = 'claude-sonnet-4-5'
pinecone_index = pinecone_client.Index(PINECONE_INDEX)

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
    correct_password = os.getenv('APP_PASSWORD', 'test123')
    if password == correct_password:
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
            if match.get('score', 0) < 0.30:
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
            return jsonify({
                'message': "I don't have information about this in the LabCast episodes.",
                'sources': []
            })

        context = "\n\n".join([
            f"[{chunk['episode']}]\n{chunk['text']}"
            for chunk in context_chunks
        ])

        system_prompt = "You are LabCast AI, answering questions about biomedical science and laboratory medicine from the MedLabConvo podcast. Answer based only on the provided context. If the context does not contain relevant information, say so clearly. Keep answers concise and cite the episode when relevant."

        user_prompt = f"Context from LabCast episodes:\n{context}\n\nQuestion: {user_message}\n\nAnswer based only on the context provided."

        response = anthropic_client.messages.create(
            model=CLAUDE_MODEL,
            max_tokens=1024,
            system=system_prompt,
            messages=[{"role": "user", "content": user_prompt}]
        )

        return jsonify({
            'message': response.content[0].text,
            'sources': [
                {'episode': chunk['episode'], 'score': f"{chunk['score']:.2f}"}
                for chunk in context_chunks
            ]
        })

    except Exception as e:
        print(f"Error in /chat: {e}")
        return jsonify({'error': str(e)}), 500

@app.route('/health', methods=['GET'])
def health():
    return jsonify({'status': 'ok'})

if __name__ == '__main__':
    app.run(debug=True, port=5001)