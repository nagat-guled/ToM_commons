import sys
import pandas as pd
import os
                      
if len(sys.argv) < 2:
    print("Error: Please provide at least one file path.")
    sys.exit(1)

def to_percentage(value):
    value = value.mean() * 100
    return f"{value:.1f}"

df_analysis = pd.DataFrame()
for file_path in sys.argv[1:]:
    df = pd.read_csv(file_path)
    model_name = os.path.basename(file_path).split("_")[0]
    df_analysis.loc[model_name, "overall"] = to_percentage(df["correct"])
    for order in range(5):
        df_analysis.loc[model_name, f"order_{order}"] = to_percentage(df[df["question_order"] == order]["correct"])
    count_deception = len(df[df["deception"] == True])
    count_nodeception = len(df[df["deception"] == False])
    df_analysis.loc[model_name, "deception"] = to_percentage(df[df["deception"] == True]["correct"])
    df_analysis.loc[model_name, "no deception"] = to_percentage(df[df["deception"] == False]["correct"])

df_analysis.to_csv("hitom_summary.csv")



