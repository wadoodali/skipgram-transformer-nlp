# Skip-Gram Transformer NLP

## Overview

This project explores two important Natural Language Processing (NLP) techniques: learning word embeddings using the Skip-Gram model and building a Transformer-based machine translation system.

The project is divided into two parts:

1. **Skip-Gram Word Embeddings** – Train a neural network to learn meaningful vector representations of words from text data.
2. **Transformer Machine Translation** – Build and train a Transformer model to translate English sentences into German.

The implementation is developed using PyTorch and demonstrates both word representation learning and sequence-to-sequence translation.

---

## Project Highlights

### Part 1: Skip-Gram Word Embedding Model

In the first part of the project, a Skip-Gram model is trained to learn vector representations of words from text data.

Key tasks include:

* Cleaning and tokenizing the input text
* Creating a vocabulary from the dataset
* Generating center-context word pairs using a sliding window
* Training a Skip-Gram neural network with PyTorch
* Learning word embeddings based on surrounding word contexts
* Visualizing the learned embeddings using PCA

### Part 2: Transformer-Based Machine Translation

The second part focuses on building a Transformer model for English-to-German translation.

Main components include:

* Preparing and tokenizing parallel English-German text
* Building vocabularies for both languages
* Creating batches and padded sequences for training
* Implementing a Transformer encoder-decoder architecture
* Training the model on translation data
* Evaluating translation quality using BLEU score
* Tracking model performance through loss and BLEU score plots

---

## Dataset Information

### Skip-Gram Dataset

The Skip-Gram model is trained using:

```text
word2vec_dataset.en
```

This dataset is used to generate context-target word pairs and learn word embeddings from word co-occurrence patterns.

### Machine Translation Dataset

The Transformer model uses the Europarl v7 Parallel Corpus:

```text
europarl-v7.de-en.en
europarl-v7.de-en.de
```

These files contain aligned English and German sentences that are used to train and evaluate the translation model.

**Note:** Due to size limitations, the Europarl dataset files are not included in this repository.

They can be downloaded manually from:

https://www.statmt.org/europarl/

After downloading, place the files in the project root directory:

```text
/europarl-v7.de-en.en
/europarl-v7.de-en.de
```

---

## Technologies Used

* Python
* PyTorch
* NumPy
* Matplotlib
* Scikit-Learn
* Jupyter Notebook

---

## Project Structure

```text
skipgram-transformer-nlp/
│
├── SkipGram_Transformer_NLP.ipynb
├── word2vec_dataset.en
└── README.md
```

---

## Sample Outputs

The project generates several outputs during training and evaluation:

### Skip-Gram Model

* Word embeddings learned from the training corpus
* PCA-based visualization of word vectors
* Semantic relationships between words represented in vector space

### Transformer Model

* Training loss curves across epochs
* BLEU score progression during training


---

## Learning Objectives

This project provides hands-on experience with:

* Learning word embeddings through context-based word prediction
* Understanding how Skip-Gram models capture semantic relationships
* Building Transformer architectures for sequence-to-sequence tasks
* Applying self-attention and positional encoding mechanisms
* Evaluating machine translation systems using BLEU score
* Training and analyzing deep learning models for NLP applications

---

## Repository Description

NLP project implementing Skip-Gram word embeddings and Transformer-based English-to-German machine translation using PyTorch.
