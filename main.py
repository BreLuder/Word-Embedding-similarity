from engine import ordered_sim_words
import gensim
import gensim.downloader as api

if __name__ == "__main__":
    # Load the model
    print("Loading GloVe 300 Model...")
    embeddings = api.load('glove-wiki-gigaword-300')

    # Run the function
    words_to_check = ["people", "men", "women", "children"]
    all_results = ordered_sim_words(words_to_check, embeddings, 10)

    # Print the results
    for target_word, similarity_list in all_results.items():
        print(f"Top ten most similar words to: {target_word}")
        
        for word, score in similarity_list:
            print(f"Word: {word:12} | Score: {score:.4f}")
        
        print("--------------------------------------\n")