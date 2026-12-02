#Practical 11 – Text Generation Using GPT-2
from transformers import AutoTokenizer, AutoModelForCausalLM
import torch

t = AutoTokenizer.from_pretrained("gpt2")
m = AutoModelForCausalLM.from_pretrained("gpt2")

x = t(open("sample-10kb.txt").read(),return_tensors="pt",truncation=True).input_ids
o = torch.optim.AdamW(m.parameters(),lr=0.00005)

loss = m(x,labels=x).loss
loss.backward()
o.step()

m.eval()
y = m.generate(t.encode("Artificial intelligence is",
    return_tensors="pt"),max_new_tokens=50,pad_token_id=t.eos_token_id)

print(t.decode(y[0],skip_special_tokens=True))
