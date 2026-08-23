"""
Train Evaluation Script for Agentic RAG
Runs on train.csv and calculates accuracy at the end.
"""
import pandas as pd
from pathlib import Path
from dotenv import load_dotenv
from rag2.retrieve import Retriever, PathwayRetriever, PATHWAY_AVAILABLE
from rag2.llm_judge import judge_backstory

load_dotenv()

# Configuration
USE_PATHWAY = True
PATHWAY_HOST = "127.0.0.1"
PATHWAY_PORT = 8765


def main():
    # Select retriever
    if USE_PATHWAY and PATHWAY_AVAILABLE:
        print("Using Pathway VectorStore for retrieval")
        retriever = PathwayRetriever(
            Path.cwd(),
            pathway_host=PATHWAY_HOST,
            pathway_port=PATHWAY_PORT
        )
    else:
        print("Using local retriever")
        retriever = Retriever(Path.cwd())
    
    # Load training data
    df = pd.read_csv('train.csv')
    print(f"\nLoaded {len(df)} training examples")
    
    correct = 0
    total = 0
    results = []
    
    for idx, row in df.iterrows():
        story_id = int(row['id'])
        character = row['char']
        backstory = row['content']
        book_name = row['book_name']
        gold_label = row['label'].lower()
        gold = 0 if gold_label == 'contradict' else 1
        
        print(f"\n{'='*70}")
        print(f"[{idx+1}/{len(df)}] ID {story_id}: {character} | Book: {book_name}")
        print(f"Backstory: {backstory[:80]}...")
        print(f"Gold Label: {gold_label}")
        
        try:
            result = judge_backstory(
                character=character,
                backstory=backstory,
                book_name=book_name,
                retriever=retriever
            )
            
            prediction = result.prediction
            pred_label = "consistent" if prediction == 1 else "contradict"
            is_correct = prediction == gold
            
            if is_correct:
                correct += 1
            total += 1
            
            accuracy = correct / total * 100
            
            print(f"\nPrediction: {pred_label} {'✓' if is_correct else '✗'}")
            print(f"Running Accuracy: {correct}/{total} = {accuracy:.1f}%")
            
            results.append({
                'id': story_id,
                'character': character,
                'gold': gold_label,
                'prediction': pred_label,
                'correct': is_correct,
                'rationale': result.rationale[:200]
            })
            
        except Exception as e:
            print(f"ERROR: {e}")
            total += 1
            results.append({
                'id': story_id,
                'character': character,
                'gold': gold_label,
                'prediction': 'error',
                'correct': False,
                'rationale': str(e)
            })
    
    # Final Summary
    print(f"\n\n{'='*70}")
    print("FINAL RESULTS")
    print(f"{'='*70}")
    print(f"Total Examples: {total}")
    print(f"Correct: {correct}")
    print(f"Accuracy: {correct/total*100:.1f}%")
    
    # Breakdown by label
    results_df = pd.DataFrame(results)
    
    consistent_df = results_df[results_df['gold'] == 'consistent']
    contradict_df = results_df[results_df['gold'] == 'contradict']
    
    consistent_acc = consistent_df['correct'].sum() / len(consistent_df) * 100 if len(consistent_df) > 0 else 0
    contradict_acc = contradict_df['correct'].sum() / len(contradict_df) * 100 if len(contradict_df) > 0 else 0
    
    print(f"\nConsistent Detection: {consistent_df['correct'].sum()}/{len(consistent_df)} = {consistent_acc:.1f}%")
    print(f"Contradiction Detection: {contradict_df['correct'].sum()}/{len(contradict_df)} = {contradict_acc:.1f}%")
    
    # Save results
    results_df.to_csv('train_results.csv', index=False)
    print(f"\nSaved detailed results to train_results.csv")
    
    # Show errors
    errors = results_df[results_df['correct'] == False]
    if len(errors) > 0:
        print(f"\n\nERRORS ({len(errors)} cases):")
        print("-" * 70)
        for _, err in errors.iterrows():
            print(f"ID {err['id']}: {err['character']} | Gold: {err['gold']} | Pred: {err['prediction']}")


if __name__ == "__main__":
    main()
