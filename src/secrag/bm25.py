"""BM25 over an inverted index (stdlib). Lesson 19/65; formula as in Robertson et al., "Okapi at TREC-3".

score(q, d) = sum over UNIQUE query terms t that occur in d of
              idf(t) * tf * (k1 + 1) / (tf + k1 * (1 - b + b * dl[d] / avgdl))
idf(t)      = log((N - df + 0.5) / (df + 0.5) + 1)      # smoothed: never negative

Inverted index: postings[term] = [(doc_index, tf), ...]. A query touches only the chunks that contain one of
its terms, instead of looping over all N chunks per term (what 11/07's version did).
"""
import math
import re
from collections import Counter

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text):
    """lowercase runs of letters/digits. "Vendor non-trade receivables" -> ["vendor", "non", "trade", "receivables"]."""
    return TOKEN.findall(text.lower())


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        """TODO 1 (yours): build the index from a list of chunk texts. Set:
            self.N        number of texts
            self.dl       list: token count of each text
            self.avgdl    mean of dl (use 1.0 if N == 0 or every text is empty, so search never divides by 0)
            self.postings dict term -> list of (doc_index, tf), doc_index ascending
        Return self (so BM25().fit(texts) works).
        """

        self.N = len(texts)
        self.dl = []
        
        self.postings = {}
        for i, text in enumerate(texts):
            tokens = tokenize(text)
            self.dl.append(len(tokens))
            counts = Counter(tokens)
            for term,tf in counts.items():
                self.postings.setdefault(term,[]).append((i,tf))
        
        self.avgdl = sum(self.dl) / self.N if self.N and sum(self.dl) else 1.0
        return self


        

    def idf(self, term):
        """Given. df = number of chunks containing the term = length of its postings list."""
        df = len(self.postings.get(term, ()))
        return math.log((self.N - df + 0.5) / (df + 0.5) + 1)

    def search(self, query, n=50):
        """TODO 2 (yours): the n best (doc_index, score) pairs, best first.

        - Score only chunks found in the postings of the query's UNIQUE terms (a repeated query word counts
          once; a word in no chunk contributes nothing and must not crash).
        - Only chunks with score > 0 are returned (a keyword index has no "hit" for a chunk sharing no words).
        - Ties: lower doc_index first. n <= 0 -> [].
        """
        if n <= 0:
            return []
        terms = set(tokenize(query))
        scores ={}
        for term in terms:
            idf = self.idf(term)
            postings = self.postings.get(term, ())
            for posting in postings:
                doc_index, tf = posting
                dl = self.dl[doc_index]
                numerator = tf * (self.k1 + 1)
                denominator = tf + self.k1 * (1 - self.b + self.b * dl/ self.avgdl)
                score = idf * numerator / denominator
                scores[doc_index]=scores.get(doc_index,0.0) + score
        results = [
                (doc_index, score)
                for doc_index, score in scores.items()
                if score > 0
            ]
        sorted(scores.items(), key=lambda x: (-x[1], x[0]))
        return sorted(
                    results,
                    key=lambda x: (-x[1], x[0])
            )[:n]
