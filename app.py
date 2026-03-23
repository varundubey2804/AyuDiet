import os
from flask import Flask, render_template, request, jsonify
from src.rag_integration import AyurRAGPipeline

app = Flask(__name__)

# Initialize the full pipeline once globally
print("Starting Flask app and initializing pipeline...")
pipeline = None
try:
    pipeline = AyurRAGPipeline()
except Exception as e:
    print(f"Error initializing pipeline. Make sure models and data are ready: {e}")

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/assessment')
def assessment():
    return render_template('assessment.html')

@app.route('/results')
def results():
    return render_template('results.html')

@app.route('/api/recommend', methods=['POST'])
def recommend():
    if not pipeline:
        return jsonify({"error": "Pipeline not initialized"}), 500

    data = request.json
    if not data or 'query' not in data:
        return jsonify({"error": "No query provided"}), 400

    user_query = data['query']
    
    try:
        # Get recommendations from pipeline
        result = pipeline.query(user_query)

        # Structure the response
        response = {
            "dosha": result['dosha'],
            "foods": [
                {
                    "name": f['TranslatedRecipeName'],
                    "url": f['URL'] if 'URL' in f else "#"
                } for f in result['foods']
            ],
            "advice_markdown": result['advice']
        }

        return jsonify(response)

    except Exception as e:
        print(f"Error processing query: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == '__main__':
    app.run(debug=True, host='0.0.0.0', port=5000)
