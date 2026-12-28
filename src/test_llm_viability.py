import json
import time
import urllib.request

import pandas as pd


VALIDATION_PATH = "data/processed/composite_business_docs_v0_3_validation.csv"
SERVER_URL = "http://127.0.0.1:8080/v1/chat/completions"


df = pd.read_csv(VALIDATION_PATH)

# Només una mostra per comprovar viabilitat.
row = df.iloc[0]

text = row["text"]
true_label = row["label_text"]

prompt = f"""
Classify the following business document into exactly one of these categories:

- complaint: a customer complaint or grievance about a product, service, company, or financial issue.
- job_posting: a job advertisement or description of an employment position.
- news: a journalistic news article about companies, markets, economics, or business events.
- policy_or_terms: terms of service, privacy policy, legal conditions, or similar policy text.
- product_description: a commercial description of a product and its characteristics.

Document:

{text}

Return only the class label.
""".strip()

payload = {
    "messages": [
        {
            "role": "user",
            "content": prompt,
        }
    ],
    "temperature": 0,
    "max_tokens": 20,
}

request = urllib.request.Request(
    SERVER_URL,
    data=json.dumps(payload).encode("utf-8"),
    headers={"Content-Type": "application/json"},
    method="POST",
)

start = time.perf_counter()

with urllib.request.urlopen(request) as response:
    result = json.loads(response.read().decode("utf-8"))

elapsed = time.perf_counter() - start

prediction = result["choices"][0]["message"]["content"].strip()

print("=" * 80)
print("LLM VIABILITY TEST")
print("=" * 80)
print()
print(f"True label : {true_label}")
print(f"Prediction : {prediction}")
print(f"Time       : {elapsed:.2f} seconds")
print()
print("Document:")
print(text)