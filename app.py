import http.server
import socketserver
import json
import urllib.parse
import os
from detector import ReviewDetector
from chatbot import ReviewChatbot

# Initialize models
detector = ReviewDetector()
chatbot = ReviewChatbot()
HISTORY_FILE = 'analysis_history.json'

def load_history():
    if os.path.exists(HISTORY_FILE):
        with open(HISTORY_FILE, 'r') as f:
            return json.load(f)
    return []

def save_history(history):
    with open(HISTORY_FILE, 'w') as f:
        json.dump(history, f, indent=4)

class FraudDetectionHandler(http.server.SimpleHTTPRequestHandler):
    def do_GET(self):
        if self.path == '/':
            self.path = 'templates/index.html'
            return super().do_GET()
        elif self.path == '/api/dashboard-data':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            with open('dashboard_data.json', 'r') as f:
                self.wfile.write(f.read().encode())
        elif self.path == '/api/history':
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(load_history()).encode())
        else:
            return super().do_GET()

    def do_POST(self):
        content_length = int(self.headers['Content-Length'])
        post_data = self.rfile.read(content_length)
        data = json.loads(post_data.decode())

        if self.path == '/api/analyze':
            text = data.get('text', '')
            rating = float(data.get('rating', 5.0))
            result = detector.predict(text, rating)
            
            history = load_history()
            history.insert(0, result)
            save_history(history[:50])
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps(result).encode())

        elif self.path == '/api/chat':
            query = data.get('query', '')
            response_text = chatbot.ask(query)
            
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.end_headers()
            self.wfile.write(json.dumps({"response": response_text}).encode())

PORT = 5000
with socketserver.TCPServer(("", PORT), FraudDetectionHandler) as httpd:
    print(f"Serving Fraud Detection Dashboard at http://localhost:{PORT}")
    httpd.serve_forever()
