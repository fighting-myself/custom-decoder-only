# check.py
import json

with open("tokenizer.json", "r", encoding="utf-8") as f:
    data = json.load(f)

vocab = data["vocab"]
token_to_id = data["token_to_id"]

print("Vocab size:", len(vocab))
print("First 10 tokens:", vocab[:10])

# 检查几个关键汉字是否在词表中
test_chars = ['沈', '墨', '执', '伞', '于', '雪', '山']
for c in test_chars:
    if c in token_to_id:
        print(f"'{c}' -> ID {token_to_id[c]}")
    else:
        print(f"'{c}' NOT in tokenizer!")