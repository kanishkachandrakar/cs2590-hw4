from transformers import T5TokenizerFast

tokenizer = T5TokenizerFast.from_pretrained('google-t5/t5-small')

def load_lines(path):
    with open(path) as f:
        return [l.strip() for l in f if l.strip()]

train_nl = load_lines('data/train.nl')
train_sql = load_lines('data/train.sql')
dev_nl = load_lines('data/dev.nl')
dev_sql = load_lines('data/dev.sql')

# Token lengths
train_nl_lens = [len(tokenizer(s)['input_ids']) for s in train_nl]
train_sql_lens = [len(tokenizer(s)['input_ids']) for s in train_sql]
dev_nl_lens = [len(tokenizer(s)['input_ids']) for s in dev_nl]
dev_sql_lens = [len(tokenizer(s)['input_ids']) for s in dev_sql]

# Vocab
train_nl_vocab = set()
for s in train_nl:
    train_nl_vocab.update(tokenizer.tokenize(s))
dev_nl_vocab = set()
for s in dev_nl:
    dev_nl_vocab.update(tokenizer.tokenize(s))
train_sql_vocab = set()
for s in train_sql:
    train_sql_vocab.update(tokenizer.tokenize(s))
dev_sql_vocab = set()
for s in dev_sql:
    dev_sql_vocab.update(tokenizer.tokenize(s))

# With prefix
prefix = "translate English to SQL: "
train_nl_lens_pre = [len(tokenizer(prefix + s)['input_ids']) for s in train_nl]
dev_nl_lens_pre = [len(tokenizer(prefix + s)['input_ids']) for s in dev_nl]

print("=== BEFORE PRE-PROCESSING ===")
print(f"Train examples: {len(train_nl)}")
print(f"Dev examples: {len(dev_nl)}")
print(f"Train mean NL length: {sum(train_nl_lens)/len(train_nl_lens):.2f}")
print(f"Dev mean NL length: {sum(dev_nl_lens)/len(dev_nl_lens):.2f}")
print(f"Train mean SQL length: {sum(train_sql_lens)/len(train_sql_lens):.2f}")
print(f"Dev mean SQL length: {sum(dev_sql_lens)/len(dev_sql_lens):.2f}")
print(f"Train NL vocab: {len(train_nl_vocab)}")
print(f"Dev NL vocab: {len(dev_nl_vocab)}")
print(f"Train SQL vocab: {len(train_sql_vocab)}")
print(f"Dev SQL vocab: {len(dev_sql_vocab)}")

print("\n=== AFTER PRE-PROCESSING (with task prefix) ===")
print(f"Train mean NL length (with prefix): {sum(train_nl_lens_pre)/len(train_nl_lens_pre):.2f}")
print(f"Dev mean NL length (with prefix): {sum(dev_nl_lens_pre)/len(dev_nl_lens_pre):.2f}")
print(f"Train mean SQL length: {sum(train_sql_lens)/len(train_sql_lens):.2f}")
print(f"Dev mean SQL length: {sum(dev_sql_lens)/len(dev_sql_lens):.2f}")
