# prepare_data.py
import os
import json
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from utils import get_training_text, build_simple_tokenizer

TOKENIZER_FILE = "tokenizer.json"
PARQUET_FILE = "novel_data.parquet"
SEQ_LEN = 128

def main():
    # Step 1: 获取文本
    print("Getting training text...")
    full_text = get_training_text(min_chars=60000)
    print(f"Total characters: {len(full_text)}")

    # Step 2: 构建或加载 tokenizer
    if not os.path.exists(TOKENIZER_FILE):
        print("\nBuilding tokenizer...")
        token_to_id, vocab = build_simple_tokenizer(full_text, max_vocab_size=2000)
        
        with open(TOKENIZER_FILE, "w", encoding="utf-8") as f:
            json.dump({"token_to_id": token_to_id, "vocab": vocab}, f, ensure_ascii=False)
        
        print(f"\nVocab size: {len(vocab)}")
    else:
        print("\nLoading existing tokenizer...")
        with open(TOKENIZER_FILE, "r", encoding="utf-8") as f:
            data = json.load(f)
            token_to_id = data["token_to_id"]
            vocab = data["vocab"]
        print(f"Vocab size: {len(vocab)}")

    # Step 3: 滑动窗口切分
    if not os.path.exists(PARQUET_FILE):
        print("\nTokenizing and creating sliding windows...")
        
        # 将文本转换为token
        all_tokens = []
        unknown_count = 0
        
        for c in full_text:
            token_id = token_to_id.get(c, 0)  # 未知字符使用 [PAD] (id=0)
            all_tokens.append(token_id)
            if token_id == 0:
                unknown_count += 1
        
        print(f"Total tokens: {len(all_tokens)}")
        print(f"Unknown chars: {unknown_count} ({unknown_count/len(all_tokens)*100:.2f}%)")
        
        # 生成训练样本
        records = []
        stride = SEQ_LEN  # 不重叠
        max_samples = 10000  # 最多10000个样本
        
        created_count = 0
        skipped_count = 0
        
        for i in range(0, min(len(all_tokens) - SEQ_LEN, max_samples * stride), stride):
            end_idx = i + SEQ_LEN
            if end_idx <= len(all_tokens):
                chunk = all_tokens[i:end_idx]
                
                # 允许最多20%的未知字
                unknown_ratio = chunk.count(0) / SEQ_LEN
                
                if unknown_ratio < 0.2:
                    records.append({"input_ids": chunk})
                    created_count += 1
                else:
                    skipped_count += 1
        
        print(f"\nCreated {created_count} training samples")
        print(f"Skipped {skipped_count} samples (too many unknown chars)")
        
        if created_count == 0:
            print("\nERROR: No training samples created!")
            print("Try increasing the vocab size or reducing unknown_ratio threshold.")
            return
        
        # 显示样本信息
        print("\nSample information:")
        if len(records) > 0:
            sample = records[0]["input_ids"][:20]
            decoded = "".join([vocab[t] if t < len(vocab) else "?" for t in sample])
            print(f"First sample (first 20 tokens): {decoded}")
            print(f"Unknown ratio in sample: {sample.count(0)/len(sample)*100:.1f}%")
        
        # 保存
        df = pd.DataFrame(records)
        table = pa.Table.from_pandas(df)
        pq.write_table(table, PARQUET_FILE)
        print(f"\nSaved {len(records)} samples to {PARQUET_FILE}")

if __name__ == "__main__":
    main()