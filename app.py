from flask import Flask, render_template, request, jsonify
from src.rag_integration import AyurRAGPipeline

app = Flask(__name__)

# Initialize pipeline globally
print("⏳ Loading AyurRAG Pipeline in Flask...")
try:
    pipeline = AyurRAGPipeline()
except Exception as e:
    print(f"Error loading pipeline: {e}")
    pipeline = None

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/api/consult", methods=["POST"])
def consult():
    if pipeline is None:
        return jsonify({"error": "Pipeline not initialized"}), 500

    data = request.json
    if not data or "query" not in data:
        return jsonify({"error": "No query provided"}), 400

    user_query = data["query"]
    
    try:
        result = pipeline.query(user_query)
        return jsonify(result)
    except Exception as e:
        print(f"Error processing query: {e}")
        return jsonify({"error": str(e)}), 500

if __name__ == "__main__":
    app.run(host="0.0.0.0", port=5000, debug=True)
