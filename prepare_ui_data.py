import pandas as pd
from detector import ReviewDetector
import json

def prepare_dashboard_data(limit=1000):
    print(f"Analyzing first {limit} reviews for dashboard...")
    df = pd.read_csv(r'c:\Users\sfaya\Documents\Anti\fake reviews dataset.csv').head(limit)
    detector = ReviewDetector()
    
    results = detector.analyze_batch(df)
    
    # Merge with original data and prefix pred columns to avoid collision
    results = results.rename(columns={
        'category': 'pred_category',
        'label': 'pred_label',
        'confidence': 'pred_confidence'
    })
    df = df.reset_index(drop=True)
    final_df = pd.concat([df, results.drop(columns=['text'])], axis=1)
    
    # Calculate statistics for the dashboard
    is_genuine = final_df['pred_label'] == 'Genuine'
    stats = {
        "total": int(len(final_df)),
        "genuine": int(is_genuine.sum()),
        "synthetic": int((final_df['pred_category'] == 'Synthetic (CG)').sum()),
        "suspicious": int((final_df['pred_category'] == 'Suspicious Human').sum()),
        "original_avg_rating": round(float(final_df['rating'].mean()), 2),
    }
    
    if is_genuine.any():
        stats["corrected_avg_rating"] = round(float(final_df[is_genuine]['rating'].mean()), 2)
    else:
        stats["corrected_avg_rating"] = "N/A"
    
    # Prepare reviews list for table
    reviews_list = final_df.to_dict(orient='records')
    
    data = {
        "stats": stats,
        "reviews": reviews_list
    }
    
    with open('dashboard_data.json', 'w') as f:
        json.dump(data, f, indent=4)
    print("Dashboard data prepared.")

if __name__ == "__main__":
    prepare_dashboard_data()
