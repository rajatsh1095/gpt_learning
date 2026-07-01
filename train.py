import torch
from torch.distributed.checkpoint import load_state_dict

from config import *
from tokenizer import encode, decode, chars
from model import GPTLangModel
import os

#load and encode corpus
with open("/users/rajatsharma/Downloads/kaggle/datasets/Harry_Potter_all_char_separated.txt") as f:
    text = f.read()

data = torch.tensor(encode(text), dtype=torch.long)

# train/val split
split = int(len(data) * 0.9)
train_data = data[:split]
val_data = data[split:]

#batch sampler

def get_batch(split):
    source = train_data if split == 'train' else val_data
    ix = torch.randint(len(source) - context_len, (batch_size,))
    x = torch.stack([source[i: i+context_len] for i in ix])
    y = torch.stack([source[i+1: i+context_len+1] for i in ix])
    return x.to(device), y.to(device)

#model setup

model = GPTLangModel().to(device)
#model = torch.nn.DataParallel(model) # for parallel gpu setup, cuda only
optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)

#resume from checkpoint if exists
if os.path.exists("hp_model_10000.pt"):
    checkpoint = torch.load("hp_model_10000.pt", map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model'])
    optimizer.load_state_dict(checkpoint['optimizer'])
    print("model loaded from hp_model.pt")



#loss estimator
@torch.no_grad()
def estimate_loss():
    model.eval()
    losses = {}
    for split in ['train', 'val']:
        batch_losses = torch.zeros(50)
        for k in range(50):
            x, y = get_batch(split)
            _, loss = model(x, y)
            batch_losses[k] = loss.item()

        losses[split] = batch_losses.mean()

    model.train()
    return losses

import time
# training loop
for step in range(max_steps):
    start = time.time()
    #evaluate every eval_every steps
    if step%eval_every == 0:
        losses = estimate_loss()
        print(f"step {step:4d} | train loss: {losses['train']:.4f} | val loss: {losses['val']:.4f} | time: {time.time() - start:4.2f}s")
        # if step == 5:
        #     break

    #get batch
    x, y = get_batch('train')
    # print(f"x device: {x.device}")
    # print(f"y device: {y.device}")

    # t = time.time(); logits,loss = model(x,y); print(f"forward: {time.time()-t:.2f}s")
    # t = time.time(); optimizer.zero_grad(); loss.backward(); print(f"backward: {time.time()-t:.2f}s")
    # t = time.time(); optimizer.step(); print(f"step: {time.time()-t:.2f}s")
    # break

    #forward pass
    logits, loss = model(x, y)

    #backward pass
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

# save model
torch.save({'model': model.state_dict(), 'optimizer': optimizer.state_dict}, 'hp_model.pt')
print(" model saved to hp_model.pt")
