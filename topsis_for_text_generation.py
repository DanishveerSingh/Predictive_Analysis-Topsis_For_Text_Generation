import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM

prompts = [
    "Artificial intelligence is",
    "The future of technology",
    "Machine learning will",
    "Data science helps",
    "In the next decade"
]

models = [
    "sshleifer/tiny-gpt2",
    "distilgpt2",
    "hf-internal-testing/tiny-random-gpt2",
    "openai-gpt"
]

device = "cpu"
results = []

def validate_weights_impacts(weights, impacts, num_columns):
    weights = weights.split(',')
    impacts = impacts.split(',')
    if len(weights) != len(impacts) or len(weights) != num_columns:
        raise ValueError("Number of weights, impacts, and columns must match.")
    for impact in impacts:
        if impact not in ['+', '-']:
            raise ValueError("Impacts must be '+' or '-' only.")
    weights = np.array(weights, dtype = float)
    return weights, impacts

def topsis(decision_matrix, weights, impacts):
    normalization_factor = np.sqrt((decision_matrix ** 2).sum(axis = 0))
    normalized_matrix = decision_matrix / normalization_factor
    weighted_matrix = normalized_matrix * weights
    ideal_best = []
    ideal_worst = []
    for i in range(len(impacts)):
        if impacts[i] == '+':
            ideal_best.append(weighted_matrix[:, i].max())
            ideal_worst.append(weighted_matrix[:, i].min())
        else:
            ideal_best.append(weighted_matrix[:, i].min())
            ideal_worst.append(weighted_matrix[:, i].max())
    ideal_best = np.array(ideal_best)
    ideal_worst = np.array(ideal_worst)
    distance_best = np.sqrt(((weighted_matrix - ideal_best) ** 2).sum(axis=1))
    distance_worst = np.sqrt(((weighted_matrix - ideal_worst) ** 2).sum(axis=1))
    scores = distance_worst / (distance_best + distance_worst)
    ranks = scores.argsort()[::-1] + 1
    return scores, ranks

for model_name in models:
    print("\nEvaluating:", model_name)
    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)
    model.eval()
    total_time = 0
    total_length = 0
    lengths = []
    for prompt in prompts:
        inputs = tokenizer(prompt, return_tensors="pt").to(device)
        start = time.time()
        outputs = model.generate(
            **inputs,
            max_new_tokens=20,
            do_sample=True,
            temperature=0.7
        )
        elapsed = time.time() - start
        total_time += elapsed
        generated_text = tokenizer.decode(outputs[0], skip_special_tokens=True)
        length = len(generated_text.split())
        total_length += length
        lengths.append(length)
    avg_time = total_time / len(prompts)
    avg_length = total_length / len(prompts)
    length_std = np.std(lengths)
    fluency_score = 1 / (1 + length_std)
    print(f"Avg Time      = {avg_time:.4f}")
    print(f"Avg Length    = {avg_length:.2f}")
    print(f"Fluency Score = {fluency_score:.4f}")
    results.append([fluency_score, avg_time, avg_length])

decision_matrix = np.array(results)
weights_input = "1,1,1"
impacts_input = "+,-,+"
weights, impacts = validate_weights_impacts(weights_input, impacts_input, decision_matrix.shape[1])
scores, ranks = topsis(decision_matrix, weights, impacts)
best_idx = np.argmax(scores)
print("\nTOPSIS Scores:", scores)
print("Best Model:", models[best_idx])

df = pd.DataFrame(results, columns = ["Fluency Score","Inference Time","Generated Length"])

df["Model"] = models
df["TOPSIS Score"] = scores
df["Rank"] = ranks

df = df[["Model","Fluency Score","Inference Time","Generated Length","TOPSIS Score","Rank"]]

print("\nFinal Results Table:\n")
print(df.round(4))

plt.figure(figsize = (10, 4))
plt.axis('off')
df_rounded = df.round(4)

table = plt.table(
    cellText = df_rounded.values,
    colLabels = df.columns,
    loc = 'center',
    cellLoc = 'center'
)
table.scale(1, 1.5)
table.auto_set_font_size(False)
table.set_fontsize(9)

plt.title("Model Comparison Table (TOPSIS - Text Generation)", pad = 20)
plt.tight_layout()
plt.show()

plt.figure()
plt.bar(df["Model"], df["TOPSIS Score"])
plt.title("TOPSIS Model Ranking")
plt.xlabel("Models")
plt.ylabel("TOPSIS Score")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()

plt.figure()
plt.bar(df["Model"], df["Fluency Score"])
plt.title("Fluency Score Comparison")
plt.xlabel("Models")
plt.ylabel("Fluency Score")
plt.xticks(rotation = 45)
plt.tight_layout()
plt.show()