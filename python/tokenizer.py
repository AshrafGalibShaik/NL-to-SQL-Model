import json
import re
from collections import Counter
import nltk
nltk.download('punkt')

class Tokenizer:
    def __init__(self, dataset_path, min_freq=1):
        self.word2idx = {'<PAD>': 0, '<SOS>': 1, '<EOS>': 2, '<UNK>': 3}
        self.idx2word = {0: '<PAD>', 1: '<SOS>', 2: '<EOS>', 3: '<UNK>'}
        self.min_freq = min_freq
        self.build_vocab(dataset_path)
    
    def build_vocab(self, dataset_path):
        # Load dataset
        with open(dataset_path, 'r') as f:
            data = json.load(f)
        
        # Collect words from questions and queries
        nl_words = []
        sql_words = []
        for item in data:
            nl_tokens = nltk.word_tokenize(item['question'].lower())
            sql_tokens = re.findall(r'\w+|[\=\<\>\;\*\']', item['query'].lower())
            nl_words.extend(nl_tokens)
            sql_words.extend(sql_tokens)
        
        # Build vocabularies
        nl_counter = Counter(nl_words)
        sql_counter = Counter(sql_words)
        
        # Natural language vocab
        idx = len(self.word2idx)
        for word, count in nl_counter.items():
            if count >= self.min_freq:
                self.word2idx[word] = idx
                self.idx2word[idx] = word
                idx += 1
        
        # SQL vocab (shared for simplicity in MVP)
        self.sql_word2idx = self.word2idx.copy()
        self.sql_idx2word = self.idx2word.copy()
        for word, count in sql_counter.items():
            if word not in self.sql_word2idx and count >= self.min_freq:
                self.sql_word2idx[word] = idx
                self.sql_idx2word[idx] = word
                idx += 1
    
    def tokenize_nl(self, text):
        tokens = nltk.word_tokenize(text.lower())
        return [self.word2idx.get(token, self.word2idx['<UNK>']) for token in tokens]
    
    def tokenize_sql(self, query):
        tokens = re.findall(r'\w+|[\=\<\>\;\*\']', query.lower())
        return [self.sql_word2idx.get(token, self.sql_word2idx['<UNK>']) for token in tokens]
    
    def detokenize_sql(self, indices):
        return [self.sql_idx2word.get(idx, '<UNK>') for idx in indices]