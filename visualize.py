import torch
import matplotlib.pyplot as plt
from config import *
from tokenizer import encode,decode
from model import GPTLangModel

model = GPTLangModel().to(device)

checkpoint = torch.load('hp_model_10000.pt', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

def get_attention_weights(text, layer = 0):
    tokens = encode(text)
    idx = torch.tensor([tokens], dtype=torch.long).to(device)

    # run through embedding + positional encoding
    batch, seq_len = idx.shape
    toke_emb = model.token_embedding(idx)
    pos_emb = model.position_embedding(torch.arange(seq_len, device=device))
    x = toke_emb + pos_emb

    # run through layers upto target layer
    for i, block in enumerate(model.blocks):
        if i == layer:
            x_norm = block.norm1(x)
            _, weights = block.attention(x_norm, return_weights=True)
            return weights, list(text)
        x = block(x)

#plot
def plot_attention(text, layer = 0):
    weights, chars = get_attention_weights(text, layer)
    n_heads = len(weights)
    fig, axes = plt.subplots(2,3, figsize=(15,10))
    axes = axes.flatten()

    for head_idx, (ax, w) in enumerate(zip(axes, weights)):
        w = w[0].detach().cpu().numpy() # (seq_len, seq_len)
        im = ax.imshow(w, cmap= 'Blues')
        ax.set_xticks(range(len(chars)))
        ax.set_yticks(range(len(chars)))
        ax.set_xticklabels(chars, fontsize= 8)
        ax.set_yticklabels(chars, fontsize= 8)
        ax.set_title(f"Head {head_idx+1}")
        plt.colorbar(im, ax=ax)

    plt.suptitle(f"Attention  Weights = Layer {layer+1}", fontsize=14)
    plt.tight_layout()
    plt.savefig(f'attention layer {layer+1}.png')
    print(f"saved attention layer {layer+1}.png")


#run
text = "Hermione ran to Ha"
for layer in range(n_layers):
    plot_attention(text, layer)
