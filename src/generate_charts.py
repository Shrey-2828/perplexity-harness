import json
import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import os

# Load data
with open('result/perplexity_audit_results.json', 'r') as f:
    data = json.load(f)

df = pd.DataFrame(data)

# Set style
sns.set_theme(style="whitegrid")
os.makedirs('result/charts', exist_ok=True)

# 1. Perplexity Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='model', y='perplexity', hue='precision')
plt.title('Perplexity by Model and Precision')
plt.ylabel('Perplexity')
plt.xlabel('Model')
plt.savefig('result/charts/perplexity_chart.png')
plt.close()

# 2. Cross-Entropy Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='model', y='cross_entropy', hue='precision')
plt.title('Cross-Entropy by Model and Precision')
plt.ylabel('Cross-Entropy (nats)')
plt.xlabel('Model')
plt.savefig('result/charts/cross_entropy_chart.png')
plt.close()

# 3. Bits-per-Byte Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='model', y='bits_per_byte', hue='precision')
plt.title('Bits-per-Byte by Model and Precision')
plt.ylabel('Bits-per-Byte')
plt.xlabel('Model')
plt.savefig('result/charts/bpb_chart.png')
plt.close()

# 4. Evaluation Time Chart
plt.figure(figsize=(10, 6))
sns.barplot(data=df, x='model', y='evaluation_time_sec', hue='precision')
plt.title('Evaluation Time (sec) by Model and Precision')
plt.ylabel('Time (sec)')
plt.xlabel('Model')
plt.savefig('result/charts/eval_time_chart.png')
plt.close()

print("Charts generated in result/charts/")
