import torch
from transformers import pipeline

if __name__ == "__main__":
    if torch.cuda.is_available():
        device = 0
    else:
        device = -1

    unmasker = pipeline(
        "fill-mask",
        model="ai-forever/ruBert-base",
        device=device,
        torch_dtype=torch.float16,
        top_k=10
    )

    text = "Данный этап [MASK] решающим испытанием"

    words = unmasker(text)

    for result in words:
        print(f"Слово: {result['token_str']}; вероятность слова:{result['score']}")