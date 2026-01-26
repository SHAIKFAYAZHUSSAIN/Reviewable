import pandas as pd
import os

def analyze_dataset(file_path):
    print(f"Analyzing {file_path}...")
    df = pd.read_csv(file_path)
    
    print("\n--- Class Balance ---")
    print(df['label'].value_counts())
    print(df['label'].value_counts(normalize=True))
    
    print("\n--- Info ---")
    print(df.info())
    
    print("\n--- Missing Values ---")
    print(df.isnull().sum())
    
    print("\n--- Duplicates (text_) ---")
    duplicates = df.duplicated(subset=['text_']).sum()
    print(f"Total duplicate reviews: {duplicates} ({duplicates/len(df)*100:.2f}%)")
    
    print("\n--- Categories ---")
    print(df['category'].value_counts())
    
    print("\n--- Statistics for Text Length ---")
    df['text_len'] = df['text_'].str.len()
    print(df.groupby('label')['text_len'].describe())

if __name__ == "__main__":
    dataset_path = r'c:\Users\sfaya\Documents\Anti\fake reviews dataset.csv'
    if os.path.exists(dataset_path):
        analyze_dataset(dataset_path)
    else:
        print(f"File not found: {dataset_path}")
