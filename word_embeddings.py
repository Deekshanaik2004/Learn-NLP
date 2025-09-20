# install these if not already installed:
# pip install transformers torch

from transformers import AutoTokenizer, AutoModel
import torch

def get_embeddings(sentence):
    # Load pretrained BERT model + tokenizer
    tokenizer = AutoTokenizer.from_pretrained("bert-base-uncased")
    model = AutoModel.from_pretrained("bert-base-uncased")

    # Tokenize input (convert words -> tokens -> numbers)
    inputs = tokenizer(sentence, return_tensors="pt")

    # Pass through model (to get embeddings)
    with torch.no_grad():
        outputs = model(**inputs)

    # outputs.last_hidden_state = embeddings for each token
    embeddings = outputs.last_hidden_state

    return embeddings

# ---- Console app ----
if __name__ == "__main__":
    while True:
        sentence = input("Enter a sentence (or 'quit' to exit): ")
        if sentence.lower() == "quit":
            break
        embeddings = get_embeddings(sentence)
        print("\n🔹 Embedding matrix shape:", embeddings.shape)
        print("   (batch_size, tokens, embedding_dim)\n")
        print(embeddings)  # Full matrix of numbers
        print("\n")
