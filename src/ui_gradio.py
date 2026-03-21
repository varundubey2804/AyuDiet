import gradio as gr

def format_food_output(food_list):
    """Helper to format list of dicts into a readable string"""
    output = ""
    for idx, item in enumerate(food_list, 1):
        output += f"{idx}. **{item['TranslatedRecipeName']}** ({item['Diet']})\n"
        output += f"   - *Ingredients*: {item['Ingredients'][:50]}...\n"
    return output

def launch_gradio_ui(rag_pipeline):
    def respond(user_input):
        result = rag_pipeline.query(user_input)
        
        formatted_foods = format_food_output(result['foods'])

        return f"""
🧘 **Predicted Dosha**: {result['dosha']}

🍛 **Recommended Diet**:
{formatted_foods}

📜 **Ayurvedic Guidance**:
{result['advice']}
        """

    theme = gr.themes.Soft(primary_hue="green", secondary_hue="teal")

    gr.Interface(
        fn=respond,
        inputs=gr.Textbox(label="Describe your body type, sleep habits, or symptoms", placeholder="e.g., I have dry skin, trouble sleeping, and get angry easily."),
        outputs=gr.Markdown(label="Ayurvedic Food & Lifestyle Plan"),
        title="🌿 AyurRAG — AI Ayurveda Doctor",
        description="Integrates Computer Vision (Dosha), RAG (Knowledge), and Recommender Systems (Food).",
        theme=theme
    ).launch()