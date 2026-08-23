from __future__ import annotations

import argparse
import time
from pathlib import Path

import pandas as pd
from dotenv import load_dotenv
from tqdm import tqdm

from .chunk_books import build_chunks
from .config import Paths
from .embed_index import build_embeddings

from .retrieve import Retriever


def cmd_build_index(repo_root: Path) -> None:
    paths = Paths(repo_root=repo_root)
    paths.data_dir.mkdir(parents=True, exist_ok=True)
    print("Building chunks with Pathway...")
    chunks_path = build_chunks(repo_root)
    print(f"Wrote chunks: {chunks_path}")

    print("Building embeddings...")
    emb_path, meta_path = build_embeddings(repo_root)
    print(f"Wrote embeddings: {emb_path}")
    print(f"Wrote metadata: {meta_path}")


def cmd_predict(repo_root: Path, input_csv: Path, output_csv: Path) -> None:
    load_dotenv(repo_root / ".env")

    df = pd.read_csv(input_csv)
    required = {"id", "book_name", "char", "content"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Missing columns in {input_csv}: {sorted(missing)}")

    # Optional supervised eval if present
    label_col = None
    if "label" in df.columns:
        label_col = "label"

    retriever = Retriever(repo_root)
    
    # Initialize separate file for incremental writing
    # If file exists, we could resume, but for now let's just overwrite header
    fields = ["Story ID", "Prediction", "Rationale"]
    if output_csv.exists():
        output_csv.unlink()
    
    with open(output_csv, "w") as f_out:
        pd.DataFrame(columns=fields).to_csv(f_out, index=False)

    correct_count = 0
    total_processed = 0

    print(f"Starting prediction on {len(df)} rows...")
    
    from .llm_judge import judge_backstory

    # Iterate without tqdm to allow manual prints, or use tqdm write
    pbar = tqdm(df.iterrows(), total=len(df), desc="Predict")
    
    out_rows = []

    for idx, row in pbar:
        story_id = int(row["id"])
        book_name = str(row["book_name"])
        character = str(row["char"])
        backstory = str(row["content"])

        judged = judge_backstory(
            character=character,
            backstory=backstory,
            book_name=book_name,
            retriever=retriever
        )
        time.sleep(1.0)  # Rate limit safety

        # Save result immediately
        result = {
            "Story ID": story_id,
            "Prediction": judged.prediction,
            "Rationale": judged.rationale,
        }
        out_rows.append(result)
        
        # Append to CSV
        pd.DataFrame([result]).to_csv(output_csv, mode="a", header=False, index=False)
        
        # Calculate running accuracy
        total_processed += 1
        acc_str = ""
        if label_col:
            gold_label = str(row[label_col]).lower()
            gold_int = 1 if gold_label == "consistent" else 0
            if judged.prediction == gold_int:
                correct_count += 1
            
            current_acc = correct_count / total_processed
            acc_str = f" | Acc: {current_acc:.1%}"
        
        pbar.set_description(f"Predict{acc_str}")

    print(f"\nCompleted. Wrote {total_processed} rows to {output_csv}")
    if label_col:
        final_acc = correct_count / total_processed
        print(f"Final Accuracy: {final_acc:.2%}")


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag2")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_build = sub.add_parser("build-index", help="Create chunk store + embeddings")
    p_build.set_defaults(func=lambda a: cmd_build_index(Path.cwd()))

    p_pred = sub.add_parser("predict", help="Run predictions on a CSV")
    p_pred.add_argument("--input", type=Path, default=Path("test.csv"))
    p_pred.add_argument("--output", type=Path, default=Path("results.csv"))
    p_pred.add_argument(
        "--limit",
        type=int,
        default=0,
        help="If set, run only the first N rows (useful to sanity-check on train).",
    )
    def _pred(a):
        in_df = pd.read_csv(a.input)
        if a.limit and a.limit > 0:
            tmp = a.input.with_suffix(".limited.csv")
            in_df.head(a.limit).to_csv(tmp, index=False)
            cmd_predict(Path.cwd(), tmp, a.output)
        else:
            cmd_predict(Path.cwd(), a.input, a.output)

    p_pred.set_defaults(func=_pred)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
