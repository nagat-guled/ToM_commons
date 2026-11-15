import sys
import pandas as pd
import os
from statsmodels.stats.proportion import proportion_confint


def wilson_score(correct, count):
    low, high = proportion_confint(correct, count, alpha=0.05, method="wilson")
    value = correct / count
    return f"{value*100:.1f} [{low*100:.1f}, {high*100:.1f}]"
                      
if len(sys.argv) < 2:
    print("Error: Please provide at least one file path.")
    sys.exit(1)

df_analysis = pd.DataFrame()
for file_path in sys.argv[1:]:
    df = pd.read_csv(file_path)
    model_name = os.path.basename(file_path).split("_")[0]
    df_analysis.loc[model_name, "overall"] = wilson_score(df["correct"].sum(), len(df["correct"]))
    for order in range(5):
        count_order = len(df[df["question_order"] == order])
        df_analysis.loc[model_name, f"order_{order}"] = wilson_score(df[df["question_order"] == order]["correct"].sum(), count_order)
    count_deception = len(df[df["deception"] == True])
    count_nodeception = len(df[df["deception"] == False])
    df_analysis.loc[model_name, "deception"] = wilson_score(df[df["deception"] == True]["correct"].sum(), count_deception)
    df_analysis.loc[model_name, "no deception"] = wilson_score(df[df["deception"] == False]["correct"].sum(), count_nodeception)

df_analysis.to_csv("hitom_summary.csv")



