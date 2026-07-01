with open("/users/rajatsharma/Downloads/kaggle/datasets/Harry_Potter_all_char_separated.txt") as f:
    text = f.read()


# print(f"total characters in corpus: {len(text)}")

chars = sorted(set(text))
vocab_size = len(chars)

# print(f"vocab size: {vocab_size}")
# print(f"characters in corpus: {len(chars)}")

stoi = {c: i for i, c in enumerate(chars)}

itos = {i: c for i, c in enumerate(chars)}

def encode(s):
    return [stoi[c] for c in s]

def decode(lst):
    return  ''.join([itos[i] for i in lst])

# sample = "Harry Potter"
# encoded = encode(sample)
# decoded = decode(encoded)
#
# print("original text: ", sample)
# print(f"encoded: {encoded}")
# print(f"decoded: {decoded}")
# print(f"round trip ; {sample == decoded}")

# import torch
#
# data = torch.tensor(encode(text), dtype= torch.long)

# print(f"data shape: {data.shape}")
# print(f"first 20 tokens: {data[:20]}")
# print(f"which decode to : {decode(data[:20].tolist())}")
#
#
# split = int(0.9 * len(data))
# train, val = data[:split], data[split:]
#
# print(f"train size: {len(train)}, val size: {len(val)}")