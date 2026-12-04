from gensim.models import KeyedVectors

def find_10_similarity_words(positive: list[str], negative: list[str]):
    global model

    result = model.most_similar(
        positive=positive,
        negative=negative,
        topn=10
    )

    return result

if __name__ == "__main__":
    model_path = "model.txt"
    model = KeyedVectors.load_word2vec_format(
        model_path,
        binary=False
    )

    positive = ["диван_NOUN", "вещичка_NOUN", "вещица_NOUN", "шкаф_NOUN"]
    negative = []

    words = find_10_similarity_words(
        positive,
        negative
    )

    for i, word in enumerate(words):
        print(f"{i + 1} слово: {word[0]}; вероятность слова: {word[1]}")