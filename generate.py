import torch
from config import *
from tokenizer import encode, decode
from model import GPTLangModel

#load model
model = GPTLangModel().to(device)
# model = torch.nn.DataParallel(model)
checkpoint = torch.load('hp_model_15000.pt', map_location=device, weights_only=False)
model.load_state_dict(checkpoint['model'])
model.eval()

print("model loaded successfully")
print(f"running on: {device}")

#generate
def generate(prompt, max_tokens =500, temperature = 1.0):
    #encode prompt to token ids
    token_ids = encode(prompt)
    idx = torch.tensor([token_ids], dtype=torch.long).to(device)
    # print(f"idx before generating: {idx.shape}")

    #generate
    with torch.no_grad():
        output = model.generate(idx,max_tokens, temperature=temperature)

    #decode and return
    return decode(output[0].tolist()).replace('|', '')


#run
prompt = "Hermione: What are you doing? Ron: "
result = generate(prompt, max_tokens=400, temperature=0.5)
print(f"prompt: {prompt}, result: {result}")