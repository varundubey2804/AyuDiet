# Import from the renamed integration file
from src.rag_integration import AyurRAGPipeline
from src.ui_gradio import launch_gradio_ui

if __name__ == "__main__":
    # Initialize the full pipeline once
    pipeline = AyurRAGPipeline()
    
    # Launch UI
    launch_gradio_ui(pipeline)