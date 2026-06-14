"""
embedding_engine.py

Modular utilities for generating BERT word embeddings and reducing
them to 3D coordinates via PCA.
"""

import torch
import numpy as np
from sklearn.decomposition import PCA
from transformers import AutoTokenizer, AutoModel

# Global singletons for the model and tokenizer to avoid reloading on every interaction.
_MODEL_NAME = "distilbert-base-uncased"
_tokenizer = None
_model = None
_device = None


def _load_model():
    """Lazy-load the tokenizer and model once."""
    global _tokenizer, _model, _device
    if _tokenizer is None or _model is None:
        _device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        _tokenizer = AutoTokenizer.from_pretrained(_MODEL_NAME)
        _model = AutoModel.from_pretrained(_MODEL_NAME)
        _model.to(_device)
        _model.eval()
    return _tokenizer, _model, _device


def get_word_embeddings(sentence: str):
    """
    Generate BERT embeddings for every *word* in a sentence.

    BERT uses WordPiece tokenization, which splits some words into sub-word
    tokens (e.g. "playing" -> ["play", "##ing"]).  This function averages
    the sub-word token vectors so that each original word gets a single
    high-dimensional vector.

    Parameters
    ----------
    sentence : str
        Input sentence.

    Returns
    -------
    words : list[str]
        The original words (preserving order, excluding special tokens).
    embeddings : np.ndarray, shape (n_words, hidden_size)
        The vector for each word.
    """
    tokenizer, model, device = _load_model()

    # Encode and keep track of which word each token belongs to.
    encoded = tokenizer(
        sentence,
        return_tensors="pt",
        return_offsets_mapping=False,
        add_special_tokens=True,
    )
    input_ids = encoded["input_ids"].to(device)
    attention_mask = encoded["attention_mask"].to(device)

    # word_ids maps each token index -> original word index (or None for [CLS], [SEP], etc.)
    word_ids = encoded.word_ids(batch_index=0)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
    # last_hidden_state shape: (batch, seq_len, hidden_size)
    token_embeddings = outputs.last_hidden_state[0].cpu().numpy()

    # Aggregate sub-word tokens back into whole words.
    word_to_vectors = {}
    for token_idx, word_idx in enumerate(word_ids):
        if word_idx is None:
            continue  # skip [CLS], [SEP], [PAD]
        vec = token_embeddings[token_idx]
        word_to_vectors.setdefault(word_idx, []).append(vec)

    # Reconstruct the original word list in order.
    original_words = encoded.tokens(batch_index=0)
    # Convert tokens back to words.  We can use tokenizer.convert_ids_to_tokens,
    # but that gives sub-words.  Instead, we use the offset mapping or just
    # split the original sentence.  Simpler: split on whitespace.
    words = sentence.split()

    # Average vectors for each word index and keep in original order.
    embeddings = []
    ordered_words = []
    for w_idx in sorted(word_to_vectors.keys()):
        vecs = word_to_vectors[w_idx]
        avg_vec = np.mean(vecs, axis=0)
        embeddings.append(avg_vec)
        if w_idx < len(words):
            ordered_words.append(words[w_idx])
        else:
            ordered_words.append(f"word_{w_idx}")

    return ordered_words, np.array(embeddings)


def reduce_to_3d(embeddings_list, labels_list=None, fit_on_combined=True):
    """
    Apply PCA to reduce embeddings to 3 dimensions.

    Parameters
    ----------
    embeddings_list : list[np.ndarray]
        One or more arrays of shape (n_points, hidden_size).
    labels_list : list[list[str]] | None
        Optional parallel list of word labels for each embedding array.
    fit_on_combined : bool
        If True (default) and there are multiple arrays, fit a single PCA on
        the concatenated data so all sentences share the same coordinate space.

    Returns
    -------
    coords_list : list[np.ndarray]
        Each array has shape (n_points, 3).
    labels_list : list[list[str]]
        The (possibly unchanged) word labels.
    explained_variance : float
        Total explained variance ratio of the first 3 components.
    """
    if not embeddings_list or all(e.shape[0] == 0 for e in embeddings_list):
        return [np.empty((0, 3))] * len(embeddings_list), labels_list or [[]], 0.0

    if fit_on_combined and len(embeddings_list) > 1:
        combined = np.vstack(embeddings_list)
        pca = PCA(n_components=3)
        pca.fit(combined)
        coords_list = [pca.transform(e) for e in embeddings_list]
        explained_variance = sum(pca.explained_variance_ratio_)
    else:
        pca = PCA(n_components=3)
        first = embeddings_list[0]
        pca.fit(first)
        coords_list = [pca.transform(e) for e in embeddings_list]
        explained_variance = sum(pca.explained_variance_ratio_)

    return coords_list, labels_list or [[]] * len(coords_list), explained_variance
