import pandas as pd
import json
import re
from detector import ReviewDetector

class ReviewChatbot:
    def __init__(self, data_path='dashboard_data.json'):
        with open(data_path, 'r') as f:
            data = json.load(f)
            self.reviews = pd.DataFrame(data['reviews'])
        
    def _find_reviews(self, query):
        # Handle empty or whitespace-only queries
        if not query or not query.strip():
            return pd.DataFrame()
            
        # Very simple keyword search for this lightweight implementation
        keywords = query.lower().split()
        if not keywords:
            return pd.DataFrame()
            
        # Filter reviews where text or category contains keywords
        mask = self.reviews['text_'].str.lower().apply(lambda x: any(k in x for k in keywords))
        return self.reviews[mask]

    def ask(self, query):
        relevant_reviews = self._find_reviews(query)
        
        if len(relevant_reviews) == 0:
            return "I couldn't find any reviews related to your query. Could you try different keywords?"
        
        # Summary statistics
        total = len(relevant_reviews)
        genuine = sum(relevant_reviews['pred_label'] == 'Genuine')
        fraud = sum(relevant_reviews['pred_label'] == 'Fraudulent')
        suspicious = sum(relevant_reviews['pred_label'] == 'Suspicious')
        
        avg_rating = relevant_reviews['rating'].mean()
        corrected_rating = relevant_reviews[relevant_reviews['pred_label'] == 'Genuine']['rating'].mean()
        
        response = f"I analyzed {total} reviews matching your query.\n\n"
        response += f"--- Authenticity Breakdown: ---\n"
        response += f"- Genuine: {genuine}\n"
        response += f"- Synthetic (CG): {fraud}\n"
        response += f"- Suspicious Human: {suspicious}\n\n"
        
        if not pd.isna(corrected_rating):
            response += f"Rating Insight: The original rating is {avg_rating:.1f}, but the corrected rating (excluding fraud) is {corrected_rating:.1f}.\n\n"
        else:
            response += f"High Risk: All identified reviews for this query are flagged as potentially fraudulent. I cannot provide a verified rating.\n\n"
        
        # Sample insight from genuine reviews
        genuine_texts = relevant_reviews[relevant_reviews['pred_label'] == 'Genuine']['text_'].tolist()
        if genuine_texts:
            response += f"Verified Insights: Most verified customers mention themes like: '{' '.join(genuine_texts[0].split()[:10])}...' \n"
        
        response += "\n*Note: Detection is based on linguistic patterns and statistical modeling.*"
        
        return response

if __name__ == "__main__":
    bot = ReviewChatbot()
    print(bot.ask("Home and Kitchen comfort"))
