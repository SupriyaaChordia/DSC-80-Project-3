# project.py


import pandas as pd
import numpy as np
from pathlib import Path
import re
import requests
import time


# ---------------------------------------------------------------------
# QUESTION 1
# ---------------------------------------------------------------------


def get_book(url):
    res = requests.get(url)

    time.sleep(0.5) # if this gets called in succession

    if res.status_code != 200:
        raise Exception(f"Failed to retrieve the book error with status code: {res.status_code}")

    full_content = res.text

    start = "*** START OF THE PROJECT GUTENBERG EBOOK"
    end = "*** END OF THIS PROJECT GUTENBERG EBOOK" # start and end markers of the files
    
    start_idx = full_content.find(start)
    end_idx = full_content.find(end)

    book_content = full_content[start_idx + len(start): end_idx].strip() # book content but includes book title in start marker

    remove_title_idx = book_content.find("***") + 3 # account for length after finding idx

    book_content = book_content[remove_title_idx:]

    book_content = book_content.replace('\r\n', '\n')

    return book_content


# ---------------------------------------------------------------------
# QUESTION 2
# ---------------------------------------------------------------------


def tokenize(book_string):
    book_string = book_string.strip() + '\n'
    
    paragraphs = [p.strip() for p in re.split(r'\n{2,}', book_string) if p.strip()]
    
    tokens = ['\x02']
    
    #process each paragraph
    for i, paragraph in enumerate(paragraphs):
        
        paragraph_tokens = re.findall(r'\w+(?:_\w+)*|[^\w\s_]', paragraph)
        tokens.extend(paragraph_tokens)
        tokens.append('\x03')
        
        if i < len(paragraphs) - 1:
            tokens.append('\x02')
    
    return tokens


# ---------------------------------------------------------------------
# QUESTION 3
# ---------------------------------------------------------------------


class UniformLM(object):


    def __init__(self, tokens):
        self.mdl = self.train(tokens)
        
    def train(self, tokens):
        tokens_keys = np.unique(tokens)
        p_uniform = 1/len(tokens_keys) # every unqiue token as equal chance of being selected
        p_series = pd.Series(p_uniform, index = tokens_keys) #unique tokens as keys and probs as vals
        return p_series
    
    def probability(self, words):
        words_series = pd.Series(words) # convert to series so that I can use apply
        probs = words_series.apply(lambda x: self.mdl.get(x, 0)) # default is 0, otherwise get prob from train
        return float(probs.prod()) #multiply all the probs to get tota;l prob
        
    def sample(self, M):
        tokens = np.random.choice(self.mdl.index, size=M, replace=True, p=self.mdl.values) # M sample of words in mdl with given prob of being chosen
        return ' '.join(tokens)


# ---------------------------------------------------------------------
# QUESTION 4
# ---------------------------------------------------------------------


class UnigramLM(object):
    
    def __init__(self, tokens):
        self.mdl = self.train(tokens)
    
    def train(self, tokens):
        p_series = pd.Series(tokens).value_counts()/len(tokens) # counts of unique tokens/total no of tokens
        return p_series

    def probability(self, words):
        words_series = pd.Series(words)
        probs = words_series.apply(lambda x: self.mdl.get(x, 0)) 
        return float(probs.prod()) #same as above
        
    def sample(self, M):
        tokens = np.random.choice(self.mdl.index, size=M, replace=True, p=self.mdl.values)
        return ' '.join(tokens) #same as above


# ---------------------------------------------------------------------
# QUESTION 5
# ---------------------------------------------------------------------

 
class NGramLM(object):
    
    def __init__(self, N, tokens):
        # You don't need to edit the constructor,
        # but you should understand how it works!
        
        self.N = N

        ngrams = self.create_ngrams(tokens)

        self.ngrams = ngrams
        self.mdl = self.train(ngrams)

        if N < 2:
            raise Exception('N must be greater than 1')
        elif N == 2:
            self.prev_mdl = UnigramLM(tokens)
        else:
            self.prev_mdl = NGramLM(N-1, tokens)

    def create_ngrams(self, tokens):
        tokens = tuple(tokens)
        list_of_tupes = []
        for i in range(len(tokens) - self.N + 1):
            list_of_tupes.append(tuple(tokens[i:i + self.N]))
        return list_of_tupes
        
    def train(self, ngrams):
        # Count the occurrences of each N-gram and (N-1)-gram
        ngram_counts = {}
        n_minus_1_gram_counts = {}
        
        for ngram in ngrams:
            ngram_counts[ngram] = ngram_counts.get(ngram, 0) + 1
            n_minus_1_gram = ngram[:-1]
            n_minus_1_gram_counts[n_minus_1_gram] = n_minus_1_gram_counts.get(n_minus_1_gram, 0) + 1
        
        # Calculate conditional probabilities
        data = []
        for ngram, count in ngram_counts.items():
            n1gram = ngram[:-1]
            prob = count / n_minus_1_gram_counts[n1gram]
            data.append((ngram, n1gram, prob))

        # Put it all together
        df = pd.DataFrame(data, columns=["ngram", "n1gram", "prob"])
        return df.sort_values(by="n1gram").reset_index(drop=True)
    
    def probability(self, words):
        # Convert string input to list of words if necessary
        if isinstance(words, str):
            words = words.split()
        
        # Initialize probability
        prob = 1.0
        
        # For N > 2, handle the first N-1 words using the previous models
        if self.N > 2:
            # Get probability of first word using unigram (recursively goes down)
            first_word_prob = self.prev_mdl.prev_mdl.probability([words[0]])
            if first_word_prob == 0:
                return 0
            prob *= first_word_prob
            
            # If we have at least 2 words, get bigram probability
            if len(words) > 1:
                first_bigram = tuple(words[:2])
                bigram_match = self.prev_mdl.mdl[self.prev_mdl.mdl["ngram"] == first_bigram]
                if not bigram_match.empty:
                    prob *= bigram_match["prob"].values[0]
                else:
                    return 0
            
            # If sequence is too short, return current probability
            if len(words) <= 2:
                return prob
        
        # For N=2 (bigram model)
        elif self.N == 2:
            # Handle first word using unigram model
            first_word_prob = self.prev_mdl.probability([words[0]])
            if first_word_prob == 0:
                return 0
            prob *= first_word_prob
            
            # If only one word, return current probability
            if len(words) == 1:
                return prob
        
        # Calculate probabilities for remaining N-grams
        for i in range(len(words) - self.N + 1):
            ngram = tuple(words[i:i + self.N])
            match = self.mdl[self.mdl["ngram"] == ngram]
            
            if match.empty:  # If N-gram not found, probability is 0
                return 0
            
            prob *= match["prob"].values[0]
        
        return prob

    

    def sample(self, M):
        # Transform the tokens to strings
        current_sequence = ['\x02']  # Always start with start token
        tokens_generated = 0
        
        while tokens_generated < M:
            # Get context (last N-1 tokens)
            context = tuple(current_sequence[-(self.N-1):])
            
            # Find possible next tokens
            possible_ngrams = self.mdl[self.mdl['n1gram'] == context]
            
            if not possible_ngrams.empty:
                next_tokens = [ngram[-1] for ngram in possible_ngrams['ngram']]
                probs = possible_ngrams['prob'].values
                next_token = np.random.choice(next_tokens, p=probs)
            else:
                # Backoff to smaller n-gram model
                next_token = self.prev_mdl.sample(1).split()[-1]
            
            if next_token == '\x03':  # Stop if end token reached
                break
                
            current_sequence.append(next_token)
            tokens_generated += 1
        current_sequence.append('\x03')
        # Return the sequence including start token
        return ' '.join(current_sequence)

