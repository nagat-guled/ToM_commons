import sys
import pandas as pd
from vllm import LLM, SamplingParams


def access_file():
    if len(sys.argv) < 3:
        print("Error: Please provide a file and model path.")
        sys.exit(1)
    
    df = pd.read_json(sys.argv[1], lines=False)
    return df

df = access_file()
model_id = sys.argv[2]

df = pd.DataFrame(df["data"].to_list())

df = df[df["prompting_type"]=="VP"]

def get_prompt(data):
    prompts = []
    for _, rows in data.iterrows():
        prompt = rows["prompt"]
        prompts.append(prompt)
    return prompts

llm = LLM(model=model_id)
params = SamplingParams(temperature=0, max_tokens=16384)

def prompt_model(llm, prompts):
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    results = llm.chat(conversations, params)
    return [r.outputs[0].text for r in results]

def parse_answer(response, answer, mapping):
    if "assistantfinal" not in response:
        return 0
    response = response.split("assistantfinal")[-1].strip()
    response = response.replace("*", "")
    response = response.removeprefix("Answer: ").strip()
    first_word = response.split()[0].rstrip(".,") if response else ""
    if first_word == mapping[answer] or first_word == answer:
        return 1
    else:
        return 0
    

def name_to_letter(choices):
    mapping = {}
    for option in choices.split(", "):
        letter, name = option.split(". ", 1)
        mapping[name.strip()] = letter.strip()
    return mapping


prompts = get_prompt(df)
outputs = prompt_model(llm, prompts)

correct = []
for output, (_, rows) in zip(outputs, df.head(len(outputs)).iterrows()):
    mapping = name_to_letter(rows["choices"])
    answer = parse_answer(output, rows["answer"], mapping)
    correct.append(answer)
    
df_results = df.head(len(outputs)).copy()
df_results["output"] = outputs
df_results["correct"] = correct

df_results.to_csv("gptoss_hitom.csv", index=False)


