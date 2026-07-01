import torch

#model arch

vocab_size = 76
d_model = 384 #embedding dimensions
n_heads = 6 #number of attention heads
n_layers = 6 #number of layers
d_ff = d_model * 4 #feed forward inner dimension
head_size = d_model//n_heads #number of dimensions per head
context_len = 256

#training
batch_size = 64*4
learning_rate = 0.0001
max_steps = 5000
eval_every = 500
dropout = 0.1

#device


device = torch.device("cuda" if torch.cuda.is_available() else
                      "mps" if torch.backends.mps.is_available() else "cpu")

# print(device)