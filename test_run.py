"""
Run Agentic RAG on test.csv using Pathway VectorStore
Saves predictions to submission.csv
"""
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from rag2.retrieve import Retriever, PathwayRetriever, PATHWAY_AVAILABLE
from rag2.llm_judge import judge_backstory

load_dotenv()

# Configuration: Set to True to use Pathway
USE_PATHWAY = True
PATHWAY_HOST = "127.0.0.1"
PATHWAY_PORT = 8765


def main():
    # Use Pathway if available and enabled
    if USE_PATHWAY and PATHWAY_AVAILABLE:
        print("Using Pathway VectorStore for retrieval")
        retriever = PathwayRetriever(
            Path.cwd(),
            pathway_host=PATHWAY_HOST,
            pathway_port=PATHWAY_PORT
        )
    else:
        print("Using local retriever (Pathway not enabled/available)")
        retriever = Retriever(Path.cwd())
    
    df = pd.read_csv('test.csv')
    
    results = []
    for idx, row in df.iterrows():
        test_id = row['id']
        character = row['char']
        backstory = row['content']
        book_name = row['book_name']
        
        print(f"\n{'='*70}")
        print(f"ID {test_id}: {character} | Book: {book_name}")
        print(f"Backstory: {backstory[:100]}...")
        
        try:
            result = judge_backstory(
                character=character,
                backstory=backstory,
                book_name=book_name,
                retriever=retriever
            )
            
            prediction = result.prediction  # 0=contradict, 1=consistent
            rationale = result.rationale
            
            print(f"\nPrediction: {'consistent' if prediction == 1 else 'contradict'}")
            print(f"Rationale: {rationale[:200]}...")
            
            results.append({
                'id': test_id,
                'prediction': prediction,
                'rationale': rationale
            })
        except Exception as e:
            print(f"ERROR: {e}")
            results.append({
                'id': test_id,
                'prediction': 1,  # Default to consistent on error
                'rationale': f"Error: {str(e)}"
            })
    
    # Save predictions
    results_df = pd.DataFrame(results)
    results_df.to_csv('Results.csv', index=False)
    print(f"\n\n{'='*70}")
    print(f"SAVED: Results.csv ({len(results_df)} predictions)")
    


if __name__ == "__main__":
    main()
