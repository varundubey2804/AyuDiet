# FILE NAME: src/rag_integration.py (Renamed from rag_intergation.py)

from src.classify_dosha import predict_dosha
from src.data_loader import load_all_data
from src.food_predictor import FoodRecommender
from src.rag_pipeline import init_rag

class AyurRAGPipeline:
    def __init__(self):
        print("⏳ Initializing AyurRAG Pipeline...")
        # Initialize RAG (Loads saved index)
        self.retriever, self.llm = init_rag()
        
        # Load Data
        self.prakriti, self.ayurgenix, self.food = load_all_data()
        
        # Initialize Food Recommender
        self.food_recommender = FoodRecommender(self.food)
        print("✅ Pipeline Ready!")

    def query(self, user_input: str):
        # Step 1: Predict dosha
        try:
            dosha = predict_dosha(user_input)
        except Exception as e:
            print(f"Warning: Model prediction failed ({e}), defaulting to general advice.")
            dosha = "Tridosha" # Fallback

        # Step 2: Recommend food based on dosha
        food_query = f"Best Indian food for {dosha} dosha balance"
        food_recs = self.food_recommender.recommend_foods(food_query, top_k=5)

        # Step 3: Retrieve relevant AyurGenix documents
        try:
            docs = self.retriever.invoke(user_input)
            context = "\n\n".join([d.page_content for d in docs])
        except Exception as e:
            print(f"Error retrieving documents: {e}")
            context = ""

        # Step 4: Build prompt and get LLM response
        food_names = ", ".join([f['TranslatedRecipeName'] for f in food_recs])
        
        prompt = f"""
        You are an expert Ayurvedic Doctor and Fitness Coach.
        User's dominant Dosha: {dosha}
        User Query: {user_input}
        
        Ayurvedic Knowledge Base:
        {context}
        
        Recommended Foods available:
        {food_names}
        
        Task: Provide a structured response with the following sections:
        1. Ayurvedic Guidance: Lifestyle, diet, and reasons for recommended foods.
        2. Exercise Itinerary: A short exercise plan suitable for the user's Dosha. Include easily trackable exercises like "Squats" or "Jumping Jacks" so they can be monitored via AI camera.
        """
        
        try:
            response = self.llm.invoke(prompt)
            # Handle different return types based on langchain/groq version
            advice_text = response.content if hasattr(response, 'content') else str(response)
        except Exception as e:
            print(f"Error invoking LLM: {e}")
            advice_text = "Sorry, I am currently unable to generate personalized advice. Please focus on balancing your Dosha with mindful eating and light exercise like Squats."
        
        return {
            "dosha": dosha,
            "foods": food_recs,
            "advice": advice_text
        }