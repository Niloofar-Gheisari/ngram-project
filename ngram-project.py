# Advanced N-gram program
# Features:
# 1. Compute unsmoothed unigram and bigram counts
# 2. Compare two corpora
# 3. Generate random sentences
# 4. Compute perplexity on test set

from collections import defaultdict
import random
import math

# -----------------------
# Count unigrams
def compute_unigrams(corpus):
    unigrams = defaultdict(int)
    for sentence in corpus:
        for word in sentence:
            unigrams[word] += 1
    return dict(unigrams)

# Count bigrams
def compute_bigrams(corpus):
    bigrams = defaultdict(int)
    for sentence in corpus:
        for i in range(len(sentence)-1):
            pair = (sentence[i], sentence[i+1])
            bigrams[pair] += 1
    return dict(bigrams)

# Generate a random sentence
def generate_sentence(unigrams, bigrams, max_len=15):
    sentence = ["<s>"]
    current_word = "<s>"
    while current_word != "</s>" and len(sentence) < max_len:
        # Get all possible next words
        candidates = {w2: count for (w1,w2), count in bigrams.items() if w1==current_word}
        if candidates:
            # Weighted random choice
            total = sum(candidates.values())
            r = random.uniform(0, total)
            upto = 0
            for w, c in candidates.items():
                if upto + c >= r:
                    next_word = w
                    break
                upto += c
        else:
            # fallback to unigram if no bigram
            total = sum(unigrams.values())
            r = random.uniform(0, total)
            upto = 0
            for w, c in unigrams.items():
                if upto + c >= r:
                    next_word = w
                    break
                upto += c
        sentence.append(next_word)
        current_word = next_word
    return " ".join(sentence[1:-1]) # remove <s> and </s>

# Compute probability of a sentence (unsmoothed)
def sentence_probability(sentence, unigrams, bigrams):
    prob = 1.0
    for i in range(1, len(sentence)):
        prev = sentence[i-1]
        curr = sentence[i]
        bigram_count = bigrams.get((prev, curr), 0)
        unigram_count = unigrams.get(prev, 0)
        if unigram_count == 0:
            return 0
        prob *= bigram_count / unigram_count if bigram_count > 0 else 0
    return prob

# Compute perplexity of a test set
def compute_perplexity(test_corpus, unigrams, bigrams):
    N = sum(len(sentence)-1 for sentence in test_corpus) # exclude <s>
    log_prob = 0.0
    for sentence in test_corpus:
        prob = sentence_probability(sentence, unigrams, bigrams)
        if prob == 0:
            return float('inf') # zero probability -> infinite perplexity
        log_prob += math.log(prob)
    return math.exp(-log_prob / N)

# -----------------------
# Example usage
def main():
    # Two small sample corpora
    corpus1 = [
        ["<s>", "I", "am", "Sam", "</s>"],
        ["<s>", "Sam", "I", "am", "</s>"],
        ["<s>", "I", "do", "not", "like", "green", "eggs", "and", "Sam", "</s>"]
    ]

    corpus2 = [
        ["<s>", "Hey", "how", "are", "you", "</s>"],
        ["<s>", "Did", "you", "watch", "the", "game", "last", "night", "</s>"],
        ["<s>", "Lol", "that", "was", "amazing", "</s>"]
    ]

    print("Corpus 1 statistics:")
    unigrams1 = compute_unigrams(corpus1)
    bigrams1 = compute_bigrams(corpus1)
    print("Unigrams:", unigrams1)
    print("Bigrams:", bigrams1)

    print("\nCorpus 2 statistics:")
    unigrams2 = compute_unigrams(corpus2)
    bigrams2 = compute_bigrams(corpus2)
    print("Unigrams:", unigrams2)
    print("Bigrams:", bigrams2)

    # Generate random sentences
    print("\nRandom sentence from Corpus 1:")
    print(generate_sentence(unigrams1, bigrams1))

    print("Random sentence from Corpus 2:")
    print(generate_sentence(unigrams2, bigrams2))

    # Example perplexity
    test_corpus = [
        ["<s>", "I", "am", "Sam", "</s>"],
        ["<s>", "I", "do", "not", "like", "Sam", "</s>"]
    ]
    pp = compute_perplexity(test_corpus, unigrams1, bigrams1)
    print("\nPerplexity of test corpus on Corpus 1 model:", pp)

if __name__ == "__main__":
    main()
    