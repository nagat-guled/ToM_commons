import re
import sys
import pandas as pd
from vllm import LLM, SamplingParams


def access_file():
    if len(sys.argv) < 3:
        print("Error: Please provide a file and model path.")
        sys.exit(1)
    
    df = pd.read_json(sys.argv[1], lines=False)
    return df

def get_prompt(data):
    prompts = []
    for _, rows in data.iterrows():
        prompt = rows["prompt"]
        prompts.append(prompt)
    return prompts

def prompt_model(llm, prompts, params):
    conversations = [[{"role": "user", "content": prompt}] for prompt in prompts]
    results = llm.chat(conversations, params, chat_template_kwargs={"enable_thinking": False})
    return [r.outputs[0].text for r in results]

def parse_answer(response, answer, mapping): # only take first answer to treat as non-reasoning
    if "</think>" in response:
        response = response.split("</think>")[-1]
    response = response.strip().replace("*", "")
    first_line = response.split("\n")[0].strip()
    match = re.search(r"(?<![A-Za-z])([A-O])(?:\.|$)", first_line)
    if match:
        return int(match.group(1) == mapping[answer])
    return int(answer in first_line)
    

def name_to_letter(choices):
    mapping = {}
    for option in choices.split(", "):
        letter, name = option.split(". ", 1)
        mapping[name.strip()] = letter.strip()
    return mapping

def main():
    df = access_file()
    model_id = sys.argv[2]

    df = pd.DataFrame(df["data"].to_list())

    df = df[df["prompting_type"]=="VP"]

    llm = LLM(model=model_id, tensor_parallel_size=1, max_model_len=16384, max_num_seqs=256)
    params = SamplingParams(temperature=0, max_tokens=16384)

    prompts = get_prompt(df)
    outputs = prompt_model(llm, prompts, params)

    correct = []
    for output, (_, rows) in zip(outputs, df.head(len(outputs)).iterrows()):
        mapping = name_to_letter(rows["choices"])
        answer = parse_answer(output, rows["answer"], mapping)
        correct.append(answer)
    
    df_results = df.head(len(outputs)).copy()
    df_results["output"] = outputs
    df_results["correct"] = correct

    model_name = model_id.rstrip("/").split("/")[-1]
    df_results.to_csv(f"{model_name}_hitom.csv", index=False)

if __name__ == "__main__":
    main()

