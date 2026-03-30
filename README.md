Python utility for exploring semantic relationships using Stanford's GloVe (Global Vectors for Word Representation). This tool allows users to identify the "nearest neighbors" in a 300-dimensional vector space to understand how concepts are linguistically related.

Word embeddings represent words as dense vectors of real numbers. Words that are used in similar contexts are positioned close to each other in this multidimensional space.

This project uses the glove-wiki-gigaword-300 model, which was trained on 6 billion tokens from Wikipedia and the Gigaword corpus.

Run main.py, in which a list of vocabs is defined, the function contained in engine.py identifies the top 10 most similar words between GloVe embeddings.

Requirements:
-pip install gensim

