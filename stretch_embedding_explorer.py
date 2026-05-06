"""
Module 6 Week B — Stretch: Embedding Space Explorer

This script creates:
1. Word embedding visualization using GloVe vectors
2. Document embedding visualization using DistilBERT embeddings
3. Saves both plots into the output folder

Author: Hadeel
"""

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.manifold import TSNE
from sklearn.decomposition import PCA

import torch
from transformers import AutoTokenizer, AutoModel


# =========================
# Paths
# =========================

DATA_PATH = "data/bbc_news.csv"
GLOVE_PATH = "data/glove_50k_50d.txt"
OUTPUT_DIR = "output"

os.makedirs(OUTPUT_DIR, exist_ok=True)


# =========================
# Word Categories
# =========================

WORD_CATEGORIES = {
    "Countries": [
        "jordan", "france", "germany", "brazil", "china", "india", "egypt", "canada",
        "italy", "spain", "japan", "turkey", "mexico", "australia", "sweden", "norway",
        "lebanon", "iraq", "syria", "morocco", "tunisia", "qatar", "kuwait", "oman",
        "yemen", "russia", "ukraine", "poland", "ireland", "greece", "portugal", "argentina",
        "chile", "peru", "kenya", "nigeria", "ghana", "thailand", "korea", "pakistan"
    ],
    "Sports": [
        "football", "basketball", "tennis", "cricket", "golf", "baseball", "soccer", "rugby",
        "boxing", "swimming", "running", "cycling", "athlete", "coach", "stadium", "match",
        "tournament", "league", "goal", "score", "player", "team", "referee", "winner",
        "race", "medal", "olympic", "training", "competition", "champion", "defender",
        "striker", "goalkeeper", "fitness", "injury", "season", "club", "fans", "final", "game"
    ],
    "Business": [
        "bank", "money", "market", "finance", "investment", "company", "business", "trade",
        "stock", "profit", "loss", "revenue", "cost", "salary", "tax", "budget",
        "economy", "inflation", "interest", "loan", "credit", "debt", "capital", "industry",
        "customer", "sales", "price", "growth", "income", "payment", "cash", "fund",
        "share", "merger", "startup", "contract", "manager", "office", "product", "service"
    ],
    "Technology": [
        "computer", "software", "hardware", "internet", "data", "database", "algorithm", "python",
        "network", "server", "cloud", "digital", "robot", "machine", "learning", "model",
        "application", "website", "email", "mobile", "device", "system", "code", "program",
        "security", "encryption", "platform", "technology", "artificial", "intelligence",
        "analytics", "dashboard", "sensor", "automation", "interface", "browser", "processor",
        "memory", "file", "api"
    ],
    "Emotions": [
        "happy", "sad", "angry", "fear", "joy", "love", "hate", "worry",
        "anxiety", "calm", "excited", "bored", "tired", "hope", "stress", "surprise",
        "proud", "shame", "guilt", "peace", "pain", "smile", "cry", "laugh",
        "lonely", "confused", "relaxed", "nervous", "afraid", "brave", "kind", "cruel",
        "trust", "doubt", "comfort", "grief", "pleasure", "anger", "emotion", "feeling"
    ]
}


# =========================
# Load GloVe
# =========================

def load_glove_vectors(glove_path, required_words):
    """
    Load only the required GloVe vectors to save memory.
    """
    vectors = {}

    with open(glove_path, "r", encoding="utf-8") as file:
        for line in file:
            values = line.strip().split()
            word = values[0]

            if word in required_words:
                vector = np.array(values[1:], dtype="float32")
                vectors[word] = vector

    return vectors


def prepare_word_embeddings():
    """
    Prepare 200 words from 5 categories and return vectors, labels, and words.
    """
    selected_words = []
    selected_labels = []

    for category, words in WORD_CATEGORIES.items():
        for word in words:
            selected_words.append(word)
            selected_labels.append(category)

    required_words = set(selected_words)
    glove_vectors = load_glove_vectors(GLOVE_PATH, required_words)

    final_words = []
    final_labels = []
    final_vectors = []

    for word, label in zip(selected_words, selected_labels):
        if word in glove_vectors:
            final_words.append(word)
            final_labels.append(label)
            final_vectors.append(glove_vectors[word])

    print(f"Loaded {len(final_words)} GloVe word vectors.")

    return final_words, final_labels, np.array(final_vectors)


# =========================
# Dimensionality Reduction
# =========================

def reduce_to_2d(vectors, method="tsne", random_state=42):
    """
    Reduce high-dimensional vectors to 2D using t-SNE or PCA.
    """
    if method == "tsne":
        n_samples = len(vectors)

        if n_samples <= 30:
            perplexity = 5
        else:
            perplexity = 30

        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            learning_rate="auto",
            init="pca",
            random_state=random_state
        )

        return reducer.fit_transform(vectors)

    if method == "pca":
        reducer = PCA(n_components=2, random_state=random_state)
        return reducer.fit_transform(vectors)

    raise ValueError("method must be either 'tsne' or 'pca'")


# =========================
# Plot Word Embeddings
# =========================

def plot_word_embeddings(words, labels, vectors_2d):
    """
    Create annotated scatter plot for word embeddings.
    """
    plt.figure(figsize=(14, 10))

    categories = sorted(set(labels))

    for category in categories:
        indices = [i for i, label in enumerate(labels) if label == category]
        x = vectors_2d[indices, 0]
        y = vectors_2d[indices, 1]
        plt.scatter(x, y, label=category, alpha=0.75)

    words_to_annotate = [
        "jordan", "france", "football", "tennis", "bank",
        "market", "computer", "python", "happy", "angry"
    ]

    for i, word in enumerate(words):
        if word in words_to_annotate:
            plt.annotate(
                word,
                (vectors_2d[i, 0], vectors_2d[i, 1]),
                fontsize=9,
                alpha=0.9
            )

    plt.title("2D Visualization of GloVe Word Embeddings using t-SNE")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, "word_embedding_visualization.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved word embedding plot to: {output_path}")


# =========================
# DistilBERT Document Embeddings
# =========================

def load_bbc_articles():
    """
    Load 20 BBC articles with at least 3 articles per category.
    Expected columns: category, text
    """
    df = pd.read_csv(DATA_PATH)

    # Adjust these column names if your file uses different names
    category_col = "category"
    text_col = "text"

    if category_col not in df.columns or text_col not in df.columns:
        raise ValueError(
            f"Expected columns '{category_col}' and '{text_col}'. "
            f"Available columns are: {list(df.columns)}"
        )

    selected_articles = []

    categories = ["business", "entertainment", "politics", "sport", "tech"]

    for category in categories:
        category_df = df[df[category_col].str.lower() == category].head(4)
        selected_articles.append(category_df)

    selected_df = pd.concat(selected_articles).reset_index(drop=True)

    print(f"Selected {len(selected_df)} BBC articles.")

    return selected_df, text_col, category_col


def get_distilbert_embeddings(texts):
    """
    Compute document embeddings using DistilBERT.
    Uses mean pooling over token embeddings.
    """
    model_name = "distilbert-base-uncased"

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    model = AutoModel.from_pretrained(model_name)

    model.eval()

    embeddings = []

    for text in texts:
        inputs = tokenizer(
            text,
            return_tensors="pt",
            truncation=True,
            padding=True,
            max_length=512
        )

        with torch.no_grad():
            outputs = model(**inputs)

        token_embeddings = outputs.last_hidden_state
        attention_mask = inputs["attention_mask"]

        mask = attention_mask.unsqueeze(-1).expand(token_embeddings.size()).float()
        masked_embeddings = token_embeddings * mask

        summed = torch.sum(masked_embeddings, dim=1)
        counts = torch.clamp(mask.sum(dim=1), min=1e-9)

        mean_pooled = summed / counts

        embeddings.append(mean_pooled.squeeze().numpy())

    return np.array(embeddings)


# =========================
# Plot Document Embeddings
# =========================

def plot_document_embeddings(df, vectors_2d, text_col, category_col):
    """
    Create scatter plot for BBC News document embeddings.
    """
    plt.figure(figsize=(12, 8))

    categories = sorted(df[category_col].unique())

    for category in categories:
        indices = df[df[category_col] == category].index
        x = vectors_2d[indices, 0]
        y = vectors_2d[indices, 1]
        plt.scatter(x, y, label=category, alpha=0.8)

    for i, row in df.iterrows():
        short_label = str(row[text_col])[:30].replace("\n", " ")
        plt.annotate(
            short_label,
            (vectors_2d[i, 0], vectors_2d[i, 1]),
            fontsize=7,
            alpha=0.8
        )

    plt.title("2D Visualization of BBC News DistilBERT Document Embeddings using t-SNE")
    plt.xlabel("Dimension 1")
    plt.ylabel("Dimension 2")
    plt.legend()
    plt.tight_layout()

    output_path = os.path.join(OUTPUT_DIR, "document_embedding_visualization.png")
    plt.savefig(output_path, dpi=300)
    plt.close()

    print(f"Saved document embedding plot to: {output_path}")


# =========================
# Main
# =========================

def main():
    print("Starting Embedding Space Explorer...")

    # Word-level visualization
    words, word_labels, word_vectors = prepare_word_embeddings()
    word_vectors_2d = reduce_to_2d(word_vectors, method="tsne")
    plot_word_embeddings(words, word_labels, word_vectors_2d)

    # Document-level visualization
    df, text_col, category_col = load_bbc_articles()
    doc_embeddings = get_distilbert_embeddings(df[text_col].tolist())

    # Same reduction technique: t-SNE
    doc_vectors_2d = reduce_to_2d(doc_embeddings, method="tsne", random_state=42)
    plot_document_embeddings(df, doc_vectors_2d, text_col, category_col)

    print("Embedding visualizations completed successfully.")


if __name__ == "__main__":
    main()