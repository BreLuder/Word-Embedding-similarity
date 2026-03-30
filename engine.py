import numpy as np

def cosine_similarity(vec_1, vec_2):
  prod = np.dot(vec_1,vec_2)
  norm_1 = np.linalg.norm(vec_1)
  norm_2 = np.linalg.norm(vec_2)

  sim = prod/(norm_1*norm_2)
  return sim

def ordered_sim_words(words_of_interest, embeddings, top_n):
  if not words_of_interest:
    return {}
  
  final_output = {}

  for word_name in words_of_interest:
    comparison_word = embeddings[word_name]
    my_dict = dict()
    for word in embeddings.index_to_key:
            vector = embeddings[word]
            score = cosine_similarity(comparison_word,vector)
            my_dict[word] = score
    sorted_by_score = sorted(my_dict.items(), key=lambda item: item[1], reverse=True)
    top_words = sorted_by_score[1:top_n]

    final_output[word_name] = top_words

  return final_output


