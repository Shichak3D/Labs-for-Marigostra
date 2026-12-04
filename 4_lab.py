import torch
from transformers import set_seed
from transformers import AutoTokenizer, AutoModelForCausalLM

def generate(
    model,
    tok,
    text,
    do_sample=True,
    max_length=250,
    max_new_tokens=300,
    repetition_penalty=1.15,
    top_k=40,
    top_p=0.3,
    temperature=0.85,
    num_beams=5,
    no_repeat_ngram_size=3
):

    global device

    set_seed(42)

    input_ids = tok.encode(text, return_tensors="pt").to(device)
    print(input_ids)
    print(model.generate.__globals__['__file__'])
    out = model.generate(
        input_ids,
        max_length=max_length,
        repetition_penalty=repetition_penalty,
        do_sample=do_sample,
        top_k=top_k,
        top_p=top_p,
        temperature=temperature,
        num_beams=num_beams,
        no_repeat_ngram_size=no_repeat_ngram_size,
        max_new_tokens=max_new_tokens
    )
    return list(map(tok.decode, out))

if __name__ == "__main__":
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model_name = "Gaivoronsky/ruGPT-3.5-13B-fp16"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name).to(device)

    prompt = """В тихой комнате любой внезапный крик или резкое движение может сильно встревожить маленького ребенка, а обиженный человек просто отворачивается и встает к собеседнику боком. Но он так разозлился, что резко отвернулся от меня, встал ко мне"""

    print(generate(
        model, tokenizer, prompt
    )[0])
