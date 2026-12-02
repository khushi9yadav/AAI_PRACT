#Practical 3- Chatbot
from transformers import AutoTokenizer, AutoModelForCausalLM

t = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
m = AutoModelForCausalLM.from_pretrained("microsoft/DialoGPT-medium")

while True:
    s = input("You: ")
    if s == "exit":
        break
    x = t.encode(s+t.eos_token,return_tensors="pt")
    y = m.generate(x,max_new_tokens=50,pad_token_id=t.eos_token_id)
    print("Bot:",t.decode(y[0,x.shape[1]:],skip_special_tokens=True))
