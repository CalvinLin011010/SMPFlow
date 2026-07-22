# Processed YooChoose Data

The directory contains the processed YooChoose benchmark consumed directly by `SMPFlow.py`.

## Statistics

| File | Rows | Purpose |
|---|---:|---|
| `train_data.df` | 427,129 | Training interactions |
| `val_data.df` | 57,062 | Validation interactions |
| `test_data.df` | 55,245 | Test interactions |
| `data_statis.df` | 1 | Sequence and catalog metadata |

The three interaction splits contain 539,436 rows in total. The catalog contains 9,514 real items with IDs from 0 through 9,513. ID 9,514 is reserved for padding. Every stored history has length 10.

## Schema

Each interaction split is a pickled pandas DataFrame with three columns:

| Column | Meaning |
|---|---|
| `seq` | A length-10 list of historical item IDs padded with 9,514 |
| `len_seq` | The effective history length used by the sequence encoder |
| `next` | The target next-item ID |

`data_statis.df` contains `seq_size = 10` and `item_num = 9514`.

Load a split with:

```python
import pandas as pd

train = pd.read_pickle("data/yoochoose/train_data.df")
```

Pickle deserialization can execute arbitrary code. Load these files only after verifying their origin and hashes.

## Integrity

| File | SHA-256 |
|---|---|
| `data_statis.df` | `9c8efa2a88fa4f5470ea9d46b3e71c2bc19af54f41116d2274db4c560914df5b` |
| `train_data.df` | `faec5336b5aa616bd0a4666b148b890f378059f97bf845958e838b0c250bf718` |
| `val_data.df` | `fce45a6897510fad31f9db4d5b686c4d1d33def69daf2e30d4698c4808481b33` |
| `test_data.df` | `8bd08f43cfab8793f7ffe308bb6fad68a0345502134dcdd6eb0944eec86368ec` |

YooChoose is a third-party public benchmark. The original dataset terms and attribution requirements apply.
