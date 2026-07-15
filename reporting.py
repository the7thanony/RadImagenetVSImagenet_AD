from __future__ import annotations

from pathlib import Path

import pandas as pd


def build_comparison_table(results, output_dir, caption, label):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    rows = []
    for result in results:
        rows.append(
            {
                "Dataset": result.get("dataset"),
                "Model": result.get("model_family"),
                "Pretrain": result.get("pretrain"),
                "Accuracy": f"{result['accuracy'] * 100:.2f}",
                "Precision": f"{result['precision'] * 100:.2f}",
                "Recall": f"{result['recall'] * 100:.2f}",
                "F1 (Macro)": f"{result['f1_macro'] * 100:.2f}",
                "F1 (Wt.)": f"{result['f1_weighted'] * 100:.2f}",
                "AUC-ROC": f"{result['auc_macro'] * 100:.2f}",
            }
        )

    df = pd.DataFrame(rows)
    csv_path = output_dir / "comparison_table.csv"
    tex_path = output_dir / "comparison_table.tex"
    df.to_csv(csv_path, index=False)

    latex = df.to_latex(index=False, escape=False, caption=caption, label=label, column_format="l l l r r r r r r")
    latex = latex.replace("\\toprule", "\\hline").replace("\\midrule", "\\hline").replace("\\bottomrule", "\\hline")
    tex_path.write_text(latex, encoding="utf-8")

    print(f"\n  Comparison CSV  -> {csv_path}")
    print(f"  Comparison TeX  -> {tex_path}")
    print("\n" + "=" * 72)
    print(df.to_string(index=False))
    print("=" * 72)
    return df
