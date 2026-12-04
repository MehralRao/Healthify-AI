import os
from flask import Flask, render_template, request, jsonify
from flask_limiter import Limiter
from flask_limiter.util import get_remote_address
from healthify_engine import healthify_agent
app = Flask(__name__)
app.config['MAX_CONTENT_LENGTH'] = 32768
limiter = Limiter(get_remote_address, app=app, default_limits=['60 per hour'], storage_uri='memory://')
@app.get('/')
def home(): return render_template('index.html')
@app.get('/health')
def health(): return {'status':'ok'}
@app.post('/api/chat')
@limiter.limit('8 per minute; 40 per day')
def chat():
    data = request.get_json(silent=True)
    if not isinstance(data, dict): return jsonify(error='Invalid request'),400
    message = data.get('message')
    if not isinstance(message,str) or not message.strip() or len(message)>1200: return jsonify(error='Enter a message of 1–1200 characters.'),400
    history = data.get('history', [])
    if not isinstance(history,list): history=[]
    history = [{'role':x['role'],'content':x['content'][:1800]} for x in history[-8:] if isinstance(x,dict) and x.get('role') in ('user','assistant') and isinstance(x.get('content'),str)]
    return jsonify(healthify_agent(message.strip(), history))
@app.errorhandler(429)
def limited(e): return jsonify(error='Demo request limit reached. Try again later.'),429
if __name__=='__main__': app.run(host='127.0.0.1',port=int(os.getenv('PORT','5000')))
