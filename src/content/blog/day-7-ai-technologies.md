---
title: "Day 7: AI Technologies — Tokens, Embeddings and Vector Databases, and How RAG Works"
description: "The plumbing behind modern AI apps: why tokens decide what an AI costs and how much it can read, how embeddings turn meaning into lists of numbers, and how vector databases search millions of them in milliseconds, with word vectors and a vector index built in Python. Then a step-by-step guide to RAG, retrieval-augmented generation: how an LLM answers from your own documents, how to chunk, retrieve and prompt, how to measure it, and what goes wrong, with a working mini RAG pipeline."
pubDate: 2026-12-31T09:00:00+06:00
category: ai-series
tags: ["AI", "Embeddings", "Vector Databases", "RAG", "Beginners", "Python"]
draft: false
---

This is **Day 7** of the series. [Day 1](/blog/day-1-introduction-to-ai/) introduced AI and its history, [Day 2](/blog/day-2-understanding-ai/) showed how a model learns, [Day 3](/blog/day-3-machine-learning/) covered machine learning, [Day 4](/blog/day-4-deep-learning/) explained neural networks, [Day 5](/blog/day-5-generative-ai/) introduced generative AI, and [Day 6](/blog/day-6-large-language-models/) took apart large language models. Today is about the technologies that sit around an LLM and make it useful in real apps:

1. [**Tokens, embeddings and vector databases**](#13--what-are-tokens-embeddings-and-vector-databases-in-ai) How AI counts text, how it turns meaning into numbers, and how it searches millions of those numbers in a blink.
2. [**RAG, retrieval-augmented generation**](#14--what-is-rag-retrieval-augmented-generation-and-how-does-it-work) How a chatbot answers from your own documents instead of only from memory, step by step.

There are four short Python examples that run as they are, and every output shown is real. The first needs NumPy (`pip install numpy`), and the other three need NumPy and scikit-learn (`pip install numpy scikit-learn`). A fifth snippet shows how to send a RAG prompt to a real model. That one needs an account and an API key, so no output is shown for it. You can skip all the code and still follow the whole day.

---

## 13 · What Are Tokens, Embeddings, and Vector Databases in AI?

Yesterday we looked inside an LLM. Today we look at three pieces of plumbing that almost every AI app is built on:

| Piece | What it is | Everyday analogy |
|---|---|---|
| **Token** | The unit an AI reads and writes: a word or a piece of a word | The coins an AI is paid in, and the size of its desk |
| **Embedding** | A list of numbers that captures what a piece of text *means* | A map address for meaning: similar ideas live on the same street |
| **Vector database** | A store that finds the embeddings closest to a given one, fast, among millions | A librarian who shelves books by topic, so she can walk straight to the right shelf |

They fit together like this:

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="g7a-t g7a-d">
<title id="g7a-t">From a question to the closest matches: tokens, an embedding and a vector database</title>
<desc id="g7a-d">Five boxes in a row. Step 1, text: a question about library hours on Friday. Step 2, tokens: the question is split into pieces. Step 3, embedding: an embedding model turns the whole question into one list of numbers. Step 4, vector database: millions of stored vectors are searched for the closest ones. Step 5, nearest matches: the opening hours page scores 0.82 and the printing page 0.31. An arrow leads down to a final box: an LLM writes the answer from those pages, which is RAG, covered in Part 14.</desc>
<defs><marker id="g7a-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="34">1 TEXT</text>
<text class="t-mono" x="146" y="34">2 TOKENS</text>
<text class="t-mono" x="268" y="34">3 EMBEDDING</text>
<text class="t-mono" x="390" y="34">4 VECTOR DB</text>
<text class="t-mono" x="512" y="34">5 MATCHES</text>
<rect class="s-box a-glow" x="24" y="46" width="104" height="74"/>
<text class="t-small" x="34" y="72">"Library hours</text>
<text class="t-small" x="34" y="90">on Friday?"</text>
<rect class="s-box a-glow" x="146" y="46" width="104" height="74" style="--at: 1s"/>
<text class="t-small" x="156" y="72">Library | hours</text>
<text class="t-small" x="156" y="90">| on | Friday</text>
<text class="t-small" x="156" y="108">| ?</text>
<rect class="s-box a-glow" x="268" y="46" width="104" height="74" style="--at: 2s"/>
<text class="t-small" x="278" y="72">[0.12, −0.48,</text>
<text class="t-small" x="278" y="90">0.91, … ]</text>
<text class="t-small" x="278" y="108">one vector</text>
<rect class="s-key a-glow" x="390" y="46" width="104" height="74" style="--at: 3s"/>
<text class="t-small" x="400" y="72">millions of</text>
<text class="t-small" x="400" y="90">stored vectors,</text>
<text class="t-small" x="400" y="108">searched fast</text>
<rect class="s-box a-glow" x="512" y="46" width="104" height="74" style="--at: 4s"/>
<text class="t-small" x="522" y="72">Opening</text>
<text class="t-small" x="522" y="90">hours 0.82</text>
<text class="t-small" x="522" y="108">Printing 0.31</text>
<path class="s-line" d="M128 83H142" marker-end="url(#g7a-h)"/>
<path class="s-line" d="M250 83H264" marker-end="url(#g7a-h)"/>
<path class="s-line" d="M372 83H386" marker-end="url(#g7a-h)"/>
<path class="s-line" d="M494 83H508" marker-end="url(#g7a-h)"/>
<path class="s-line" d="M564 120V164" marker-end="url(#g7a-h)"/>
<rect class="s-out a-glow" x="352" y="168" width="264" height="50" style="--at: 5s"/>
<text class="t-strong" x="364" y="190">An LLM writes the answer</text>
<text class="t-small" x="364" y="208">from those pages: that's RAG, Part 14</text>
<path class="s-flow" pathLength="100" d="M24 83H564V168"/>
<text class="t-small" x="24" y="186">Part 13 is steps 2 to 4:</text>
<text class="t-small" x="24" y="204">counting, meaning, searching.</text>
<text class="t-mono" x="24" y="248">THE SCORES ARE ILLUSTRATIVE · 1.0 WOULD BE A PERFECT MATCH</text>
</svg>
</div>
<figcaption><b>Fig. 01</b> <span>The path a question takes in a typical AI search or chat-with-your-documents app. Tokens are how the text is counted and read, the embedding captures its meaning, and the vector database finds the stored pieces of text that mean something similar.</span></figcaption>
</figure>

Let's take them one at a time.

### Tokens: a quick recap, and why they matter in practice

[Day 6 explained](/blog/day-6-large-language-models/#step-1-text-becomes-tokens) what tokens are and how a tokenizer learns them: start with single characters and keep gluing together the pairs that appear most often. Common words end up as one token, and rare words are spelled out from a few pieces. Every LLM reads tokens and writes tokens, never letters.

That sounds like an internal detail, but tokens show up everywhere you touch an AI product:

| Where tokens show up | What it means for you |
|---|---|
| **Price** | Paid AI services charge per token, usually per million tokens, with output tokens priced higher than input tokens |
| **Context window** | The limit on how much a model can read at once is a number of tokens: everything you send plus everything it writes back |
| **Answer length** | Apps and APIs set a maximum number of tokens for the reply. Hit it and the answer stops mid-sentence |
| **Speed** | The model writes one token per step, so a longer answer takes longer |
| **Rate limits** | Services cap how many tokens you may use per minute |
| **Languages** | The same sentence can need more tokens in one language than another, so it costs more and fits less |

A useful rule of thumb for English: **one token is about four characters, or about three-quarters of a word**. So 1,000 tokens is roughly 750 words, and a 300-page book is a few hundred thousand tokens. Every model family has its own tokenizer, though, so the exact count for the same text differs from model to model. When the number matters, for a bill or a hard limit, count with the provider's own tool.

Languages that were less common in a tokenizer's training text get split into smaller pieces. Bangla, Hindi, Arabic and many other languages can need noticeably more tokens than English for the same meaning, which is why newer tokenizers with bigger vocabularies are designed to cover more languages well.

Tokens aren't only for text, either. Models that read images cut a picture into small square **patches**, each of which becomes a token. Audio is cut into short slices of sound. Once everything is tokens, the same Transformer from [Day 6](/blog/day-6-large-language-models/#step-3-attention-lets-words-look-at-each-other) can process it all.

| | Text token | Image token | Audio token |
|---|---|---|---|
| A piece of… | A word or part of a word | A small square patch of the picture | A short slice of sound |
| Comes from | A tokenizer with a fixed vocabulary | Cutting the image into a grid | Cutting the sound wave into frames |
| Then becomes | A vector (an embedding) | A vector | A vector |

That last row is the bridge to the next idea. Whatever the token is, the first thing a model does with it is turn it into a vector.

### Embeddings: meaning as a list of numbers

Think of a map. Every place on it has an address of two numbers, latitude and longitude. Places that are close on the map have similar numbers. Dhaka and Gazipur have similar coordinates; Dhaka and Lisbon don't. You can measure how close two places are just by comparing their numbers, without knowing anything else about them.

An **embedding** is the same trick for meaning. It's a list of numbers, a **vector**, that places a piece of text on a map of meaning, so that texts with similar meanings get similar numbers. The map doesn't have 2 directions but hundreds or thousands, which is how it can keep track of so many kinds of similarity at once: topic, tone, language, whether it's a question, and many more that have no neat name.

| | A map address | An embedding |
|---|---|---|
| Numbers | 2 (latitude, longitude) | Hundreds to a few thousand |
| Close numbers mean | Places near each other | Texts with similar meaning |
| Who decides the numbers | Surveyors measuring the Earth | A model that learned from lots of text |
| What each number means | A clear direction: north, east | Usually no clear meaning on its own; only the whole list makes sense |

You already met one kind of embedding on [Day 6](/blog/day-6-large-language-models/#step-2-tokens-become-vectors): every token an LLM reads is swapped for a learned vector. Apps use a second kind just as often. An **embedding model** reads a whole sentence, paragraph or page and returns **one** vector for all of it. That's what makes it possible to search documents by meaning.

| | Token embeddings | Text embeddings |
|---|---|---|
| One vector per… | Token | Whole piece of text: a sentence, a paragraph, a page |
| Lives | Inside an LLM, as its first step | Comes out of a separate embedding model |
| Used for | Feeding the rest of the network | Search, recommendations, grouping, RAG |
| Does "bank" get one vector everywhere? | Yes, at the start; later layers adjust it to the context | No: "river bank" and "bank loan" give different text vectors, because the model reads the whole text |

### How close are two vectors?

To use embeddings, you need a way to measure how close two of them are. There are three common choices:

| Measure | What it computes | Reads as |
|---|---|---|
| **Cosine similarity** | The angle between the two vectors, ignoring their length | 1 means the same direction, 0 unrelated, −1 opposite |
| **Dot product** | Multiply the vectors number by number and add up | Bigger means more similar. Same as cosine when the vectors are scaled to length 1 |
| **Euclidean distance** | The straight-line distance between the two points | 0 means identical; bigger means further apart |

Cosine similarity is the most popular for text. Picture each embedding as an arrow from the centre of the map. Texts about the same thing point in roughly the same direction, whatever their length.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 272" role="img" aria-labelledby="g7b-t g7b-d">
<title id="g7b-t">Cosine similarity compares the directions of two arrows</title>
<desc id="g7b-d">Three arrows start from the same point. Arrow A, for "a cat sleeps on the sofa", and arrow B, for "a kitten naps on a couch", point in nearly the same direction, with a small angle between them: cosine similarity about 0.9, similar meaning. Arrow C, for "the bus leaves at noon", points in a very different direction, with a wide angle to A: cosine similarity about 0.1, unrelated. A note says the angle matters, not the length of the arrows.</desc>
<defs><marker id="g7b-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">EACH EMBEDDING AS AN ARROW</text>
<path class="s-line" d="M50 250L290 120" marker-end="url(#g7b-h)"/>
<path class="s-line" d="M50 250L260 80" marker-end="url(#g7b-h)"/>
<path class="s-line" d="M50 250L300 236" marker-end="url(#g7b-h)"/>
<circle class="s-point" cx="50" cy="250" r="4"/>
<path class="s-curve" d="M120.3 211.9A80 80 0 0 0 112.2 199.7"/>
<path class="s-faint s-dash" d="M169.8 243.3A120 120 0 0 0 155.5 192.9"/>
<text class="t-strong" x="298" y="122">A</text>
<text class="t-strong" x="266" y="76">B</text>
<text class="t-strong" x="308" y="242">C</text>
<text class="t-small" x="176" y="224">wide angle</text>
<path class="s-flow" pathLength="100" d="M50 250L290 120"/>
<path class="s-flow" pathLength="100" d="M50 250L260 80" style="--at: 0.4s"/>
<path class="s-flow s-flow--back" pathLength="100" d="M50 250L300 236" style="--at: 0.8s"/>
<text class="t-strong" x="356" y="56">A</text>
<text class="t-small" x="374" y="56">"a cat sleeps on the sofa"</text>
<text class="t-strong" x="356" y="78">B</text>
<text class="t-small" x="374" y="78">"a kitten naps on a couch"</text>
<text class="t-strong" x="356" y="100">C</text>
<text class="t-small" x="374" y="100">"the bus leaves at noon"</text>
<path class="s-faint" d="M356 118H616"/>
<rect class="s-key a-glow" x="356" y="128" width="260" height="46" style="--at: 1s"/>
<text class="t-strong" x="368" y="148">A and B: cosine about 0.9</text>
<text class="t-small" x="368" y="165">small angle, similar meaning</text>
<rect class="s-box a-glow" x="356" y="184" width="260" height="46" style="--at: 3s"/>
<text class="t-strong" x="368" y="204">A and C: cosine about 0.1</text>
<text class="t-small" x="368" y="221">wide angle, unrelated</text>
<text class="t-mono" x="356" y="256">THE ANGLE MATTERS, NOT THE LENGTH</text>
</svg>
</div>
<figcaption><b>Fig. 02</b> <span>A flat sketch with made-up numbers. Real embeddings have hundreds of directions, but the idea is the same: A and B share almost no words, yet they point the same way because they mean nearly the same thing.</span></figcaption>
</figure>

Notice that "a cat sleeps on the sofa" and "a kitten naps on a couch" share only the word "a". A search that matches words would call them unrelated. An embedding search calls them nearly identical. That's the whole reason embeddings matter.

Here's cosine similarity worked out by hand, with tiny vectors of two numbers each:

| | Vector | Dot product with A | Length | Cosine with A |
|---|---|---|---|---|
| A | (3, 4) | 3×3 + 4×4 = 25 | 5 | 25 ÷ (5 × 5) = **1.00** |
| B | (4, 3) | 3×4 + 4×3 = 24 | 5 | 24 ÷ (5 × 5) = **0.96** |
| C | (4, −3) | 3×4 + 4×(−3) = 0 | 5 | 0 ÷ (5 × 5) = **0.00** |

The length of each vector is worked out with Pythagoras: √(3² + 4²) = 5. Real embeddings do exactly this, just with a thousand numbers instead of two.

### Example 1: word embeddings from scratch

Where do the numbers come from? In 1957 the linguist J. R. Firth summed up an old idea: you can tell what a word means from the company it keeps. "Cat" and "kitten" appear next to the same words: *drinks*, *milk*, *chases*, *sleeps*. "Bus" appears next to *drive*, *fuel* and *school*. If you describe each word by its neighbours, words with similar meanings get similar descriptions.

This example builds word embeddings that way, from 28 short sentences. It counts which words appear near each other, keeps the pairs that meet more often than chance would suggest (a score called **PPMI**), and then squeezes each word's long row of counts down to just 8 numbers with a standard technique called **SVD**, which keeps as much of the pattern as 8 numbers can hold. Then it measures cosine similarity:

```python
import numpy as np

text = """the cat drinks milk . the dog drinks water . the kitten drinks milk .
the puppy drinks water . the cat chases the mouse . the dog chases the cat .
the kitten chases the ball . the puppy chases the ball . i eat rice for lunch .
i eat bread for breakfast . we eat mango for dessert . we eat rice for dinner .
she eats bread with butter . he eats mango with rice . i drive the car to work .
we drive the bus to school . she rides the bike to work . he rides the bus to town .
the car needs fuel . the bus needs fuel . the bike needs air . the dog sleeps all day .
the cat sleeps all day . the kitten sleeps in the sun . the puppy sleeps in the sun .
i cook rice at home . we cook bread at home . she parks the car at home ."""

# Drop small grammar words, so only the words that carry meaning are counted
small = {"the", "i", "we", "she", "he", "for", "to", "at", "with", "all", "in"}
words = [w for w in text.split() if w not in small]
vocab = sorted(set(words) - {"."})
idx = {w: i for i, w in enumerate(vocab)}

# 1. Count how often each word appears within 2 places of each other word
counts = np.zeros((len(vocab), len(vocab)))
for i, w in enumerate(words):
    if w == ".":
        continue
    for j in range(max(0, i - 2), min(len(words), i + 3)):
        if j != i and words[j] != ".":
            counts[idx[w], idx[words[j]]] += 1

# 2. Keep the pairs that meet more often than chance (PPMI), then squeeze each row to 8 numbers (SVD)
expected = counts.sum(1, keepdims=True) * counts.sum(0, keepdims=True) / counts.sum()
with np.errstate(divide="ignore"):
    ppmi = np.maximum(np.log(counts / expected), 0)
U, S, _ = np.linalg.svd(ppmi)
vectors = U[:, :8] * S[:8]          # every word is now a list of 8 numbers: its embedding

def cosine(a, b):
    return a @ b / (np.linalg.norm(a) * np.linalg.norm(b))

print(f"{len(vocab)} words, each now a vector of {vectors.shape[1]} numbers")
print("cat =", np.round(vectors[idx["cat"]], 2))
print()
for word in ["cat", "rice", "car"]:
    sims = [(cosine(vectors[idx[word]], vectors[i]), w) for i, w in enumerate(vocab) if w != word]
    top = sorted(sims, reverse=True)[:3]
    print(f"closest to {word!r}: " + ", ".join(f"{w} ({s:.2f})" for s, w in top))
print()
print(f"cat vs kitten: {cosine(vectors[idx['cat']], vectors[idx['kitten']]):.2f}")
print(f"cat vs bus:    {cosine(vectors[idx['cat']], vectors[idx['bus']]):.2f}")
```

```text
37 words, each now a vector of 8 numbers
cat = [ 0.74 -2.7   1.27 -0.02  1.06 -0.61  0.16 -0.23]

closest to 'cat': kitten (0.97), dog (0.96), puppy (0.94)
closest to 'rice': eats (0.82), dessert (0.81), bread (0.81)
closest to 'car': bus (0.87), bike (0.70), rides (0.55)

cat vs kitten: 0.97
cat vs bus:    -0.01
```

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 214" role="img" aria-labelledby="g7c-t g7c-d">
<title id="g7c-t">The closest words in Example 1, by cosine similarity</title>
<desc id="g7c-d">Three small bar charts from Example 1's real output. Closest to cat: kitten 0.97, dog 0.96, puppy 0.94. Closest to rice: eats 0.82, dessert 0.81, bread 0.81. Closest to car: bus 0.87, bike 0.70, rides 0.55. Below, cat against kitten scores 0.97, while cat against bus scores minus 0.01, because they never share neighbours.</desc>
<text class="t-mono" x="24" y="30">CLOSEST TO "CAT"</text>
<text class="t-small" x="24" y="62">kitten</text>
<rect class="s-fill--key a-grow" x="84" y="50" width="97" height="16"/>
<text class="t-small" x="187" y="62">0.97</text>
<text class="t-small" x="24" y="92">dog</text>
<rect class="s-fill a-grow" x="84" y="80" width="96" height="16" style="--at: 0.2s"/>
<text class="t-small" x="186" y="92">0.96</text>
<text class="t-small" x="24" y="122">puppy</text>
<rect class="s-fill a-grow" x="84" y="110" width="94" height="16" style="--at: 0.4s"/>
<text class="t-small" x="184" y="122">0.94</text>
<text class="t-mono" x="228" y="30">CLOSEST TO "RICE"</text>
<text class="t-small" x="228" y="62">eats</text>
<rect class="s-fill a-grow" x="288" y="50" width="82" height="16" style="--at: 1s"/>
<text class="t-small" x="376" y="62">0.82</text>
<text class="t-small" x="228" y="92">dessert</text>
<rect class="s-fill a-grow" x="288" y="80" width="81" height="16" style="--at: 1.2s"/>
<text class="t-small" x="375" y="92">0.81</text>
<text class="t-small" x="228" y="122">bread</text>
<rect class="s-fill--key a-grow" x="288" y="110" width="81" height="16" style="--at: 1.4s"/>
<text class="t-small" x="375" y="122">0.81</text>
<text class="t-mono" x="432" y="30">CLOSEST TO "CAR"</text>
<text class="t-small" x="432" y="62">bus</text>
<rect class="s-fill--key a-grow" x="492" y="50" width="87" height="16" style="--at: 2s"/>
<text class="t-small" x="585" y="62">0.87</text>
<text class="t-small" x="432" y="92">bike</text>
<rect class="s-fill a-grow" x="492" y="80" width="70" height="16" style="--at: 2.2s"/>
<text class="t-small" x="568" y="92">0.70</text>
<text class="t-small" x="432" y="122">rides</text>
<rect class="s-fill a-grow" x="492" y="110" width="55" height="16" style="--at: 2.4s"/>
<text class="t-small" x="553" y="122">0.55</text>
<path class="s-faint" d="M24 150H616"/>
<text class="t-small" x="24" y="176"><tspan class="t-strong">cat vs kitten: 0.97</tspan>   they share neighbours: drinks, milk, chases, sleeps</text>
<text class="t-small" x="24" y="200"><tspan class="t-strong">cat vs bus: −0.01</tspan>   no neighbours in common, so no similarity</text>
</svg>
</div>
<figcaption><b>Fig. 03</b> <span>The real output of Example 1. Nobody told the program that a kitten is a young cat or that a bus is a vehicle. It worked out who belongs with whom just from which words keep the same company.</span></figcaption>
</figure>

Three lessons:

1. **Meaning comes from context.** The animals cluster together, the foods cluster together, and the vehicles cluster together, though no one labelled anything. This is the same unsupervised pattern-finding as [Day 3](/blog/day-3-machine-learning/#unsupervised-learning-finding-patterns-with-no-answers).
2. **It's a bit rough.** "Rice" lands closest to "eats" rather than another food, because with 28 sentences there isn't much to go on. Real embedding models learn from billions of sentences and are much sharper.
3. **The numbers themselves mean little.** Look at the vector for "cat": `[0.74 -2.7 1.27 …]`. No single number says "animal". Only comparing whole vectors tells you anything.

This counting-and-squeezing method is close to how word vectors were made before neural networks took over. **Word2vec** (2013) got its vectors a different way, by training a small network to predict a word's neighbours, but the idea behind it is the same: words that keep the same company get similar vectors.

### Where real embeddings come from

Modern embedding models are neural networks, usually Transformers like the ones in Day 6, trained with a clever twist called **contrastive learning**. The model is shown pairs of texts that belong together, such as a question and its answer, a headline and its article, or a search and the page someone clicked. Training pulls the vectors of each matching pair closer together and pushes them away from the vectors of unrelated texts. After millions of pairs, texts that mean similar things end up close, even when they share no words at all.

| Year | Milestone | What it added |
|---|---|---|
| 1957 | J. R. Firth's "company it keeps" idea | Meaning can be read from context |
| 1990s | Counting methods such as latent semantic analysis | Document vectors from word counts, squeezed with SVD, much like Example 1 |
| 2013 | **Word2vec**, from Google | Fast, good word vectors from a small network; "king − man + woman ≈ queen" |
| 2014 | **GloVe**, from Stanford | Word vectors built from global co-occurrence counts |
| 2018 | **BERT**, from Google | Vectors that change with context: "bank" differs in "river bank" and "bank loan" |
| 2019 | **Sentence-BERT** | One good vector for a whole sentence, fast enough for search |
| 2021 | **CLIP**, from OpenAI | Images and text in the *same* space: a photo of a dog lands near the words "a dog" |
| Today | Embedding models from AI companies, and many open ones | Long inputs, many languages, and sizes to suit different budgets |

Today you have two broad ways to get embeddings:

| | An embedding API | An open model you run yourself |
|---|---|---|
| Examples | OpenAI's `text-embedding-3-small` and `text-embedding-3-large`; Google, Cohere, Voyage AI and others offer their own | Models from the Sentence Transformers library, such as the small `all-MiniLM-L6-v2`, which turns any sentence into 384 numbers |
| Setup | An account, a key and an internet connection | Download the model once, then it runs on your own machine |
| Cost | A small fee per token embedded | Free, apart from your hardware |
| Privacy | Your text is sent to the provider | Your text never leaves your machine |
| Quality | Usually strong across many languages | Ranges from good to excellent; bigger open models rival the APIs |

Model names change, so check the provider's current list before you pick one. When you compare them, look at:

* **Languages.** If your documents are in Bangla, test with Bangla. Many models are strongest in English.
* **Size of the vector.** Typically from a few hundred to a few thousand numbers. Longer vectors can hold more detail, but they take more storage and make searches slower.
* **Longest input.** Each model has a maximum number of tokens it can embed at once. Longer text has to be cut into pieces first, which is exactly what RAG's chunking step does.
* **Your own test.** Public leaderboards help, but a model that ranks high on them can still do worse on your documents than one that ranks lower.

There's one rule you must never break: **the question and the documents must be embedded by the same model.** Each model builds its own map. Coordinates from one model's map are meaningless on another's, just as a street address in Dhaka tells you nothing in Lisbon. If you switch embedding models, you have to embed all your documents again.

### What embeddings are used for

Once text is a vector, "how similar are these?" becomes a quick calculation. That one ability powers a surprising number of things:

| Use | How embeddings help | Example |
|---|---|---|
| **Semantic search** | Find texts that *mean* the same as the search, not just ones that share its words | Searching "laptop won't turn on" finds a help page titled "Computer doesn't start" |
| **RAG** | Find the right pieces of your documents to give an LLM | Part 14 |
| **Recommendations** | Suggest items whose vectors are close to ones the person liked | "Similar articles", "more like this" |
| **Grouping** | Cluster similar texts with k-means, as on Day 3 | Sorting thousands of customer reviews into themes |
| **Classification** | Feed the vector to a simple classifier, like the ones from Day 3 | Spam or not spam, which department a ticket belongs to |
| **Finding duplicates** | Two texts with nearly identical vectors are probably the same thing | Merging duplicate questions on a forum |
| **Spotting the odd one out** | A vector far from all the others is unusual | Flagging a strange transaction description |
| **Searching images with words** | Image and text vectors in one space, as in CLIP | Typing "beach at sunset" into your phone's photo search |

### Vector databases: searching by meaning, fast

Now suppose you have embedded a million pages. A question comes in, you embed it, and you want the ten pages whose vectors are closest. The obvious way is to compare the question with all million vectors and keep the best ten. That's called **exact search**, or brute force. It's perfectly accurate, and it's the same nearest-neighbour idea as [Day 3's first learner](/blog/day-3-machine-learning/#learner-1-ask-the-neighbours), just with far more neighbours.

The trouble is speed. A million vectors of a thousand numbers each is a billion multiplications per question. For one question that's fine. For thousands of users asking at once, over a billion stored vectors, it's far too slow.

A **vector database** solves this. It stores vectors along with the text and details they came from, and it builds an **index**, a clever structure that lets it find the nearest vectors while checking only a small fraction of them. The price is that the answer is *approximate*: once in a while it misses one of the true closest vectors. This is called **approximate nearest neighbour** search, or **ANN**.

Think of a library. Exact search is reading the spine of every book in the building. An index is the library's system of sections and shelves: you walk to "Cooking", then to "Rice dishes", and look only there. You'll almost always find what you want. Once in a while, a great recipe was shelved under "Travel" and you miss it.

A single record in a vector database usually looks like this:

| Field | Example | Why it's there |
|---|---|---|
| **ID** | `handbook-p12-chunk3` | To find, update or delete it later |
| **Vector** | `[0.021, -0.113, 0.087, …]` | What the search compares |
| **Text** | "The loan period is 3 weeks…" | What you show the user or give the LLM |
| **Metadata** | source: handbook.pdf, page: 12, updated: 2026-11-02, team: library | For filtering ("only this year's documents") and for citing sources |

### How a vector index works

There are several kinds of index. Two ideas cover most of them.

**Idea 1: group first, then search only the nearby groups.** Before any searches, the database splits all the vectors into clusters, often with the same **k-means** you met on Day 3. Each cluster has a centre. When a question arrives, it first finds the few cluster centres closest to the question, then compares the question only with the vectors inside those clusters. This is called an **IVF** index, short for "inverted file".

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 276" role="img" aria-labelledby="g7d-t g7d-d">
<title id="g7d-t">A cluster index searches only the clusters nearest the query</title>
<desc id="g7d-d">On the left, stored vectors drawn as dots, grouped into six oval clusters, each with a centre. A query point sits between two clusters at the bottom right. Dashed lines join the query to the centres of those two nearest clusters, which are highlighted. Only the dots in those two clusters are compared with the query. On the right, three steps: before any search, group all vectors into clusters with k-means; when a query comes, find the nearest cluster centres; then compare only with the vectors in those clusters. A note at the bottom: far fewer comparisons, much faster, but a true match in a skipped cluster is missed.</desc>
<ellipse class="s-ring" cx="90" cy="80" rx="58" ry="36"/>
<path class="s-pts" d="M62 70h0M92 62h0M116 86h0M78 96h0M104 72h0"/>
<ellipse class="s-ring" cx="214" cy="68" rx="58" ry="34"/>
<path class="s-pts" d="M186 60h0M214 82h0M240 58h0M228 76h0M196 78h0"/>
<ellipse class="s-ring" cx="300" cy="120" rx="52" ry="34"/>
<path class="s-pts" d="M278 110h0M302 132h0M326 116h0M290 128h0M314 104h0"/>
<ellipse class="s-ring" cx="96" cy="196" rx="60" ry="36"/>
<path class="s-pts" d="M70 186h0M98 208h0M124 190h0M84 204h0M110 180h0"/>
<ellipse class="s-key a-glow" cx="216" cy="208" rx="56" ry="34" style="--at: 1.5s"/>
<path class="s-pts" d="M192 200h0M218 220h0M242 204h0M206 214h0M230 192h0"/>
<ellipse class="s-key a-glow" cx="318" cy="210" rx="44" ry="32" style="--at: 1.5s"/>
<path class="s-pts" d="M300 204h0M324 222h0M340 202h0M314 192h0"/>
<path class="s-line s-dash" d="M266 160L218 206"/>
<path class="s-line s-dash" d="M266 160L316 208"/>
<circle class="s-dot a-glow" cx="266" cy="160" r="8"/>
<text class="t-strong t-end" x="254" y="166">query</text>
<circle class="s-ping" cx="266" cy="160" r="12"/>
<path class="s-faint" d="M370 30V244"/>
<text class="t-strong" x="388" y="56">1 · Before any search</text>
<text class="t-small" x="388" y="76">group all the vectors into clusters,</text>
<text class="t-small" x="388" y="94">for example with k-means (Day 3)</text>
<text class="t-strong" x="388" y="128">2 · When a query comes</text>
<text class="t-small" x="388" y="148">find the few cluster centres</text>
<text class="t-small" x="388" y="166">closest to it</text>
<text class="t-strong" x="388" y="200">3 · Search only there</text>
<text class="t-small" x="388" y="220">compare the query with the vectors</text>
<text class="t-small" x="388" y="238">in those clusters, and skip the rest</text>
<text class="t-mono" x="24" y="266">FAR FEWER CHECKS · BUT A MATCH IN A SKIPPED CLUSTER IS MISSED</text>
</svg>
</div>
<figcaption><b>Fig. 04</b> <span>An IVF index, simplified. Here the query is compared with 9 of the 29 dots. With a million vectors in a thousand clusters, visiting a handful of clusters means checking well under 1% of them.</span></figcaption>
</figure>

**Idea 2: build a network of shortcuts.** The most popular index today is **HNSW**, short for "hierarchical navigable small world", first described in 2016. It links every vector to a few of its near neighbours, forming a network. Then it adds layers on top: each higher layer keeps only a random few of the vectors, linked over longer distances. A search starts at the top layer, hops to whichever neighbour is closest to the query, drops down a layer when it can't get any closer, and repeats until it reaches the bottom.

It's like finding a house in a country you don't know. First you take a highway to the right city, then main roads to the right neighbourhood, then local streets to the right door. You never look at most of the houses in the country.

<figure class="fig" style="--cycle: 9s">
<div class="fig-art">
<svg viewBox="0 0 640 300" role="img" aria-labelledby="g7e-t g7e-d">
<title id="g7e-t">An HNSW index: from long jumps at the top to short steps at the bottom</title>
<desc id="g7e-d">Three stacked layers of linked points. The top layer has three points far apart, the middle layer five, and the bottom layer eleven, which is every stored vector. A search path starts at the left of the top layer, jumps right to the point nearest the query, drops down to the middle layer, takes one step right, drops to the bottom layer, and takes one short step left to the point nearest the query, which is highlighted. The query is marked below the bottom layer.</desc>
<rect class="s-box" x="24" y="40" width="446" height="50"/>
<rect class="s-box" x="24" y="120" width="446" height="50"/>
<rect class="s-box" x="24" y="200" width="446" height="50"/>
<path class="s-faint s-dash" d="M70 65V225M290 65V225M430 65V225M160 145V225M360 145V225"/>
<path class="s-edges" d="M70 65H430"/>
<path class="s-edges" d="M70 145H430"/>
<path class="s-edges" d="M70 225H455"/>
<circle class="s-node" cx="70" cy="65" r="8"/>
<circle class="s-node" cx="290" cy="65" r="8"/>
<circle class="s-node" cx="430" cy="65" r="8"/>
<circle class="s-node" cx="70" cy="145" r="7"/>
<circle class="s-node" cx="160" cy="145" r="7"/>
<circle class="s-node" cx="290" cy="145" r="7"/>
<circle class="s-node" cx="360" cy="145" r="7"/>
<circle class="s-node" cx="430" cy="145" r="7"/>
<circle class="s-node" cx="70" cy="225" r="6"/>
<circle class="s-node" cx="110" cy="225" r="6"/>
<circle class="s-node" cx="160" cy="225" r="6"/>
<circle class="s-node" cx="210" cy="225" r="6"/>
<circle class="s-node" cx="250" cy="225" r="6"/>
<circle class="s-node" cx="290" cy="225" r="6"/>
<circle class="s-node s-node--lit a-glow" cx="330" cy="225" r="7" style="--at: 4s"/>
<circle class="s-node" cx="360" cy="225" r="6"/>
<circle class="s-node" cx="400" cy="225" r="6"/>
<circle class="s-node" cx="430" cy="225" r="6"/>
<circle class="s-node" cx="455" cy="225" r="6"/>
<path class="s-curve" d="M70 65H290V145H360V225H330"/>
<path class="s-flow" pathLength="100" d="M70 65H290V145H360V225H330"/>
<path class="s-dot" d="M330 262L336 274H324Z"/>
<text class="t-small" x="344" y="273">query</text>
<text class="t-mono" x="24" y="30">START HERE</text>
<text class="t-mono" x="488" y="58">TOP LAYER</text>
<text class="t-small" x="488" y="76">a few points,</text>
<text class="t-small" x="488" y="92">long jumps</text>
<text class="t-mono" x="488" y="138">MIDDLE LAYER</text>
<text class="t-small" x="488" y="156">more points,</text>
<text class="t-small" x="488" y="172">shorter jumps</text>
<text class="t-mono" x="488" y="218">BOTTOM LAYER</text>
<text class="t-small" x="488" y="236">every vector,</text>
<text class="t-small" x="488" y="252">short steps</text>
<text class="t-mono" x="24" y="292">HOP CLOSER · DROP DOWN · REPEAT</text>
</svg>
</div>
<figcaption><b>Fig. 05</b> <span>A simplified HNSW search. The thick line is the path: one long jump on the top layer, a shorter one in the middle, and a single short step at the bottom. In a real index each point has many links, and the bottom layer holds every vector.</span></figcaption>
</figure>

| Index | Idea | Good at | Trade-off |
|---|---|---|---|
| **Flat** (no index) | Compare with every vector | Perfect accuracy; fine up to tens of thousands of vectors | Slow for millions |
| **IVF** | Group into clusters; search only the nearest few | Big collections; tunable speed | Can miss matches in clusters it skips |
| **HNSW** | Layered network of shortcuts | Very fast and accurate; the most common default | Uses more memory; slower to build |
| **Quantization** (such as PQ) | Store each vector in compressed form | Fitting billions of vectors in memory | A little less accurate |

Real systems often combine these, for example clusters of compressed vectors. Every one of them has a dial that trades accuracy for speed.

### Example 2: building a simple vector index

Let's see that dial in action. This example creates 100,000 random "embeddings" of 64 numbers each, grouped by topic like real ones, plus 200 questions. It first finds the true top 10 for each question by exact search. Then it builds an IVF index with 256 clusters and searches it while visiting more and more clusters:

```python
import time
import numpy as np
from sklearn.cluster import KMeans
from sklearn.datasets import make_blobs

# 100,000 stored "embeddings" of 64 numbers each, plus 200 search queries.
# Real embeddings cluster by topic, so we make clustered data too.
data, _ = make_blobs(n_samples=100_200, n_features=64, centers=300, cluster_std=9.0, random_state=0)
data /= np.linalg.norm(data, axis=1, keepdims=True)    # unit length: a dot product is now the cosine
vectors, queries = data[:100_000], data[100_000:]
k = 10

# 1. Exact search: compare each query with every stored vector
start = time.perf_counter()
exact = [np.argsort(-(vectors @ q))[:k] for q in queries]
exact_ms = (time.perf_counter() - start) * 1000 / len(queries)

# 2. A simple index (IVF): group the vectors into 256 clusters once, ahead of time
kmeans = KMeans(n_clusters=256, n_init=1, random_state=0).fit(vectors)
lists = [np.where(kmeans.labels_ == c)[0] for c in range(256)]

def ivf_search(q, n_probe):
    """Visit only the n_probe clusters whose centres are closest to the query."""
    nearest = np.argsort(-(kmeans.cluster_centers_ @ q))[:n_probe]
    ids = np.concatenate([lists[c] for c in nearest])
    best = ids[np.argsort(-(vectors[ids] @ q))[:k]]
    return best, len(ids)

print(f"exact search: checks all 100,000 vectors, {exact_ms:.2f} ms per query, finds 100% of the true top {k}")
for n_probe in [1, 4, 16, 64]:
    start = time.perf_counter()
    found, checked = 0, 0
    for q, true in zip(queries, exact):
        ids, n = ivf_search(q, n_probe)
        found += len(set(ids) & set(true))
        checked += n
    ms = (time.perf_counter() - start) * 1000 / len(queries)
    print(f"index, {n_probe:2} cluster(s): checks {checked / len(queries) / 1000:5.1f}% of vectors, "
          f"{ms:.2f} ms per query, finds {found / (k * len(queries)):.0%} of the true top {k}")
```

```text
exact search: checks all 100,000 vectors, 4.29 ms per query, finds 100% of the true top 10
index,  1 cluster(s): checks   0.4% of vectors, 0.06 ms per query, finds 64% of the true top 10
index,  4 cluster(s): checks   1.5% of vectors, 0.19 ms per query, finds 77% of the true top 10
index, 16 cluster(s): checks   6.1% of vectors, 0.73 ms per query, finds 88% of the true top 10
index, 64 cluster(s): checks  24.7% of vectors, 2.94 ms per query, finds 97% of the true top 10
```

The timings will differ on your computer, but the pattern won't.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 236" role="img" aria-labelledby="g7f-t g7f-d">
<title id="g7f-t">Example 2: the more clusters searched, the more true matches found, and the slower it gets</title>
<desc id="g7f-d">A bar chart from Example 2's real output. Exact search checks all vectors, takes 4.29 milliseconds per query and finds 100 percent of the true top 10. The index visiting 1 cluster checks 0.4 percent of vectors, takes 0.06 milliseconds and finds 64 percent. 4 clusters: 1.5 percent checked, 0.19 milliseconds, 77 percent found. 16 clusters: 6.1 percent, 0.73 milliseconds, 88 percent. 64 clusters: 24.7 percent, 2.94 milliseconds, 97 percent.</desc>
<text class="t-mono" x="24" y="28">SEARCH</text>
<text class="t-mono" x="150" y="28">SHARE OF THE TRUE TOP 10 FOUND</text>
<text class="t-mono" x="478" y="28">CHECKS</text>
<text class="t-mono" x="560" y="28">TIME</text>
<text class="t-strong" x="24" y="60">exact</text>
<rect class="s-fill a-grow" x="150" y="47" width="260" height="16"/>
<text class="t-small" x="416" y="60">100%</text>
<text class="t-small" x="478" y="60">all</text>
<text class="t-small" x="560" y="60">4.29 ms</text>
<text class="t-small" x="24" y="90">1 cluster</text>
<rect class="s-fill--key a-grow" x="150" y="77" width="166" height="16" style="--at: 0.3s"/>
<text class="t-small" x="322" y="90">64%</text>
<text class="t-small" x="478" y="90">0.4%</text>
<text class="t-small" x="560" y="90">0.06 ms</text>
<text class="t-small" x="24" y="120">4 clusters</text>
<rect class="s-fill--key a-grow" x="150" y="107" width="200" height="16" style="--at: 0.6s"/>
<text class="t-small" x="356" y="120">77%</text>
<text class="t-small" x="478" y="120">1.5%</text>
<text class="t-small" x="560" y="120">0.19 ms</text>
<text class="t-small" x="24" y="150">16 clusters</text>
<rect class="s-fill--key a-grow" x="150" y="137" width="229" height="16" style="--at: 0.9s"/>
<text class="t-small" x="385" y="150">88%</text>
<text class="t-small" x="478" y="150">6.1%</text>
<text class="t-small" x="560" y="150">0.73 ms</text>
<text class="t-small" x="24" y="180">64 clusters</text>
<rect class="s-fill--key a-grow" x="150" y="167" width="252" height="16" style="--at: 1.2s"/>
<text class="t-small" x="408" y="180">97%</text>
<text class="t-small" x="478" y="180">24.7%</text>
<text class="t-small" x="560" y="180">2.94 ms</text>
<path class="s-faint" d="M24 198H616"/>
<text class="t-small" x="24" y="222">Visit more clusters: find more of the true matches, but check more vectors and take longer.</text>
</svg>
</div>
<figcaption><b>Fig. 06</b> <span>The real output of Example 2. Visiting 16 of the 256 clusters checks about 6% of the vectors and still finds 88% of the true top 10, several times faster than exact search.</span></figcaption>
</figure>

What it shows:

* **An index is dramatically faster.** Visiting one cluster checks 0.4% of the vectors and runs about 70 times faster than exact search.
* **Speed costs accuracy.** With one cluster it finds only 64% of the true top 10, because some true neighbours sit just across the border in a cluster it skipped.
* **There's a dial.** Visiting more clusters finds more of the true matches and takes longer. Every vector database has a setting like this; you tune it until results are good enough and fast enough.
* **Scale changes the picture.** At 100,000 vectors, exact search still takes only about 4 milliseconds here. The index starts to really pay off at millions or billions of vectors, or thousands of searches per second.

In practice, losing a few of the true top 10 rarely hurts. The 11th-closest chunk is usually just as useful as the 9th.

### Vector database options

You don't have to build any of this yourself. The options fall into a few groups:

| Kind | Examples | Good when |
|---|---|---|
| **Plain arrays** | A NumPy array, as in Example 2 | A few thousand to tens of thousands of vectors; prototypes |
| **Search libraries** | **FAISS**, released by Facebook AI Research in 2017 | You want fast indexes inside your own program, without a server |
| **A vector add-on for a database you already have** | **pgvector** for PostgreSQL; vector search in Elasticsearch, OpenSearch, MongoDB Atlas and Redis | Your data already lives there, and you want vectors next to it |
| **Dedicated vector databases** | **Pinecone** (a hosted service), **Weaviate**, **Milvus**, **Qdrant**, **Chroma** (popular for small local projects) | Large collections, many users, built-in filtering and scaling |

A common beginner mistake is reaching for a big vector database too early. If you have a few thousand documents, a simple array and exact search are fast, accurate and one less thing to run. Move to an index when the numbers grow.

Two features matter more in practice than the choice of index:

* **Filtering.** Real searches come with conditions: only documents from this year, only this customer's files, only pages this user is allowed to see. Good vector databases apply these filters during the search, using the metadata stored with each vector.
* **Hybrid search.** Embeddings are great at meaning but weak at exact strings, such as a product code like "XR-2219", a rare name or an error number. Old-fashioned keyword search, whose standard scoring formula **BM25** dates back to the 1990s, is great at exactly those. Many systems run both searches and merge the results. More on this in Part 14.

| | Keyword search (such as BM25) | Vector search (embeddings) |
|---|---|---|
| Matches | The exact words in the search | The meaning of the search |
| "Laptop won't turn on" finds "computer doesn't start"? | No: no shared words | Yes |
| Finds the error code "E-4021"? | Yes, exactly | Not reliably |
| Needs a model? | No | Yes, an embedding model |
| Best | For names, codes, exact phrases | For questions in everyday words |

### Myths and facts

| Myth | Fact |
|---|---|
| "A token is a word." | Often, but not always. It can be part of a word, a space plus a word, or a single character. In English, 1,000 tokens is roughly 750 words. |
| "Each number in an embedding means something, like 'animal' or 'happy'." | Usually no single number has a clear meaning. Only comparing whole vectors tells you anything, as Example 1's "cat" vector showed. |
| "Embeddings understand text the way people do." | They capture patterns of use that track meaning surprisingly well, but they can be fooled. "I love this" and "I don't love this" can come out quite close. |
| "You can compare embeddings from different models." | Never. Each model builds its own map. Change models and you must re-embed everything. |
| "You need a vector database for any AI app." | For small collections, a plain array and exact search are simpler and just as fast. |
| "Vector search always finds the closest match." | Indexes are approximate. They trade a little accuracy for a lot of speed, as Example 2 showed. |
| "Vector search makes keyword search obsolete." | Keyword search still wins for exact names, codes and phrases. The best systems use both. |

### Key words from Part 13

| Word | Meaning |
|---|---|
| **Token** | The unit an AI reads and writes; also how its use is counted and billed |
| **Embedding** | A list of numbers that places a piece of text (or an image) on a map of meaning |
| **Vector** | A list of numbers; an embedding is one kind |
| **Embedding model** | A model that turns a piece of text into one embedding |
| **Cosine similarity** | How closely two vectors point in the same direction, from −1 to 1 |
| **Vector database** | A store that keeps vectors with their text and metadata and finds the nearest ones fast |
| **Index** | A structure that lets a search check only a small part of the vectors |
| **ANN** | Approximate nearest neighbour search: fast, and almost always right |
| **HNSW** | The most common vector index: a layered network of shortcuts |
| **Hybrid search** | Running keyword search and vector search together and merging the results |

---

## 14 · What Is RAG (Retrieval-Augmented Generation) and How Does It Work?

Imagine two exams. In a closed-book exam you answer from memory. If you half-remember something, you might write a confident guess. In an open-book exam you can look things up: you find the right page, read it, and answer from it, and you can even say which page you used.

An LLM on its own is taking a closed-book exam. **RAG**, short for **retrieval-augmented generation**, turns it into an open-book one. Before the model answers, the app **retrieves** the most relevant pieces of text from a collection of documents, **augments** the prompt by pasting them in, and then lets the model **generate** an answer based on them.

| Letter | Word | What happens |
|---|---|---|
| **R** | Retrieval | Search your documents for the pieces most relevant to the question |
| **A** | Augmented | Add those pieces to the prompt, next to the question |
| **G** | Generation | The LLM writes an answer using them |

### Why LLMs need it

[Day 6 listed](/blog/day-6-large-language-models/#what-llms-are-good-at-and-where-they-struggle) what LLMs struggle with. RAG is aimed squarely at three of those problems:

| Problem | Without RAG | With RAG |
|---|---|---|
| **Knowledge cut-off** | The model knows only what was in its training data, up to a date | It reads today's documents, so it can answer about this week's price list |
| **Private information** | It has never seen your company's handbook, your files or your customers' orders | It can search them, for the people allowed to see them |
| **Hallucinations** | When it doesn't know, it may produce a fluent, wrong guess | It answers from real text, can cite it, and can be told to say "I don't know" when the text doesn't cover the question |

There's a fourth benefit people often forget: **updating is easy**. When a policy changes, you edit one document and re-embed it. Teaching the model itself the new fact would mean training it again.

RAG doesn't make a model perfectly truthful. It can still misread a passage, or the search can bring back the wrong passage. But it moves the model from "answering from memory" to "answering from a source you can check", which is a big step.

### Where RAG came from

The name comes from a 2020 paper by Patrick Lewis and colleagues at Facebook AI Research (now part of Meta) and university partners, presented at the NeurIPS conference. They connected a language model to a search over Wikipedia. Their description: a model with two kinds of memory. One is **parametric**, the knowledge stored in the model's weights. The other is **non-parametric**, an external store of text, there a vector index of Wikipedia, that a retriever searches. The model learned to use both.

The idea of giving a question-answering system a search step is older than that, but the paper gave it the name everyone now uses. Today "RAG" means any setup where an app searches for relevant text and gives it to an LLM, whether or not anything is trained together.

### How RAG works, step by step

A RAG system has two phases. The first happens once, ahead of time, and again whenever documents change. The second happens for every question.

<figure class="fig" style="--cycle: 12s">
<div class="fig-art">
<svg viewBox="0 0 640 286" role="img" aria-labelledby="g7g-t g7g-d">
<title id="g7g-t">The two phases of RAG: indexing ahead of time, then retrieve, augment and generate for every question</title>
<desc id="g7g-d">Top row, done once ahead of time: 1, load documents such as PDFs, web pages, wikis and emails; 2, chunk them into small pieces; 3, embed each piece into a vector; 4, store the vectors in a vector database. Bottom row, done for every question: the question, "How long is a book loan?"; retrieve, which embeds the question and finds the closest chunks in the vector database; augment, which puts those chunks into the prompt; generate, where the LLM answers from them; and the answer, "3 weeks", with a source number. An arrow leads from the vector database down to the retrieve step.</desc>
<defs><marker id="g7g-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="30">ONCE, AHEAD OF TIME: INDEXING</text>
<rect class="s-box a-glow" x="24" y="42" width="104" height="72"/>
<text class="t-strong" x="34" y="64">1 · Load</text>
<text class="t-small" x="34" y="84">PDFs, pages,</text>
<text class="t-small" x="34" y="101">wikis, emails</text>
<rect class="s-box a-glow" x="146" y="42" width="104" height="72" style="--at: 1s"/>
<text class="t-strong" x="156" y="64">2 · Chunk</text>
<text class="t-small" x="156" y="84">cut them into</text>
<text class="t-small" x="156" y="101">small pieces</text>
<rect class="s-box a-glow" x="268" y="42" width="104" height="72" style="--at: 2s"/>
<text class="t-strong" x="278" y="64">3 · Embed</text>
<text class="t-small" x="278" y="84">one vector</text>
<text class="t-small" x="278" y="101">per piece</text>
<rect class="s-key a-glow" x="390" y="42" width="104" height="72" style="--at: 3s"/>
<text class="t-strong" x="400" y="64">4 · Store</text>
<text class="t-small" x="400" y="84">in a vector</text>
<text class="t-small" x="400" y="101">database</text>
<path class="s-line" d="M128 78H142" marker-end="url(#g7g-h)"/>
<path class="s-line" d="M250 78H264" marker-end="url(#g7g-h)"/>
<path class="s-line" d="M372 78H386" marker-end="url(#g7g-h)"/>
<path class="s-line s-dash" d="M442 114V144H198V172" marker-end="url(#g7g-h)"/>
<text class="t-mono" x="458" y="138">SEARCHED HERE</text>
<text class="t-mono" x="24" y="166">EVERY QUESTION</text>
<rect class="s-box a-glow" x="24" y="176" width="104" height="72" style="--at: 5s"/>
<text class="t-strong" x="34" y="198">Question</text>
<text class="t-small" x="34" y="218">"How long is</text>
<text class="t-small" x="34" y="235">a book loan?"</text>
<rect class="s-key a-glow" x="146" y="176" width="104" height="72" style="--at: 6s"/>
<text class="t-strong" x="156" y="198">Retrieve</text>
<text class="t-small" x="156" y="218">embed it, find</text>
<text class="t-small" x="156" y="235">closest chunks</text>
<rect class="s-box a-glow" x="268" y="176" width="104" height="72" style="--at: 7s"/>
<text class="t-strong" x="278" y="198">Augment</text>
<text class="t-small" x="278" y="218">put the chunks</text>
<text class="t-small" x="278" y="235">in the prompt</text>
<rect class="s-box a-glow" x="390" y="176" width="104" height="72" style="--at: 8s"/>
<text class="t-strong" x="400" y="198">Generate</text>
<text class="t-small" x="400" y="218">LLM answers</text>
<text class="t-small" x="400" y="235">from them</text>
<rect class="s-out a-glow" x="512" y="176" width="104" height="72" style="--at: 9s"/>
<text class="t-strong" x="522" y="198">Answer</text>
<text class="t-small" x="522" y="218">"3 weeks [1]"</text>
<text class="t-small" x="522" y="235">with sources</text>
<path class="s-line" d="M128 212H142" marker-end="url(#g7g-h)"/>
<path class="s-line" d="M250 212H264" marker-end="url(#g7g-h)"/>
<path class="s-line" d="M372 212H386" marker-end="url(#g7g-h)"/>
<path class="s-line" d="M494 212H508" marker-end="url(#g7g-h)"/>
<path class="s-flow" pathLength="100" d="M24 78H442V144H198V212H564"/>
<text class="t-mono" x="24" y="276">R = RETRIEVE · A = AUGMENT · G = GENERATE</text>
</svg>
</div>
<figcaption><b>Fig. 07</b> <span>The whole RAG pipeline. The top row turns your documents into a searchable store; the bottom row runs in a second or two for every question. The LLM itself is never retrained: all the new knowledge arrives through the prompt.</span></figcaption>
</figure>

| Phase | Step | What happens | Tools people use |
|---|---|---|---|
| Indexing | 1. **Load** | Read the documents and pull out their text, keeping titles, headings and page numbers | PDF readers, web scrapers, connectors to wikis and drives |
| Indexing | 2. **Chunk** | Cut each document into pieces small enough to search and to fit in a prompt | Splitters by size, sentence, paragraph or heading |
| Indexing | 3. **Embed** | Turn every chunk into a vector with an embedding model | An embedding API or an open model |
| Indexing | 4. **Store** | Save each vector with its text and metadata | A vector database, or a plain array for small collections |
| Every question | 5. **Retrieve** | Embed the question with the *same* model and find the closest chunks, often with keyword search too | The vector database's search |
| Every question | 6. **Rerank** (optional) | A second, more careful model reorders the top results and keeps the best few | A reranking model |
| Every question | 7. **Augment** | Build a prompt: instructions, the chunks found, then the question | A prompt template |
| Every question | 8. **Generate** | The LLM writes the answer, ideally citing which chunk each fact came from | Any LLM |

### Chunking: cutting documents into the right-sized pieces

Why not just embed each whole document? Two reasons. First, one vector for a 50-page handbook is a blurry average of everything in it. It won't be close to a question about one small rule on page 37. Second, you want to put only the relevant part in the prompt, not all 50 pages.

So documents are cut into **chunks**. Anthropic's guide to retrieval notes that chunks are usually no more than a few hundred tokens each. Getting the size right is a balancing act:

| | Chunks too small | Chunks too big |
|---|---|---|
| Example | Single sentences | Whole chapters |
| Problem | A chunk loses its context: "It costs 200 taka" doesn't say *what* costs 200 taka | The vector blurs many topics together, so it matches no question well |
| Effect on search | Finds precise bits, but they may be meaningless alone | Finds the right area, but stuffs the prompt with text that isn't needed |

There are several ways to cut:

| Method | How it works | Good for |
|---|---|---|
| **Fixed size** | Every N tokens, often with some overlap so a sentence cut at the edge appears in both chunks | Quick to set up; works on anything |
| **By sentence or paragraph** | Cut at natural breaks, then merge small pieces up to a size limit | Ordinary prose |
| **By structure** | Follow the document's own headings, sections, table rows or code functions | Manuals, contracts, web pages, code |
| **By meaning** | Start a new chunk where the topic shifts, detected with embeddings | Long text without clear headings |

Whatever you choose, keep the **metadata**: which document, which section, which page. You need it to filter searches and to show the user where an answer came from.

### Example 3: a mini RAG pipeline

Here is a complete RAG pipeline, minus the LLM, on six short help pages from a made-up city library. It chunks them, embeds the chunks, retrieves the best matches for a question, and builds the prompt an LLM would receive.

To keep it runnable with no downloads, it uses scikit-learn's **TF-IDF** as a stand-in for a real embedding model. TF-IDF turns text into a vector of word weights: words that are rare across all the chunks, like "printing", get a high weight, and common ones count for less. It's a keyword method, not a meaning method, and you'll see that difference in the output.

```python
import re
from sklearn.feature_extraction.text import TfidfVectorizer

docs = {   # six short help pages of a made-up city library
    "Membership": "Anyone who lives in the city can join the library. Bring a photo ID and a recent utility bill to the front desk. "
                  "It costs 200 taka a year, and it is free for students and for people over 65. "
                  "Your card is printed while you wait. If you lose it, a new one costs 50 taka.",
    "Borrowing books": "You can borrow up to 6 books at a time. The loan period is 3 weeks. "
                       "You can renew a loan twice, online or at the desk, unless someone else has reserved the book. "
                       "Late returns cost 5 taka per book per day.",
    "Laptop loans": "Members can borrow a laptop for use inside the building. Ask at the help desk and leave your library card. "
                    "The loan lasts 4 hours. Laptops must not leave the building. "
                    "If one is damaged, you pay for the repair.",
    "Study rooms": "There are 8 study rooms for groups of 2 to 6 people. Book one online up to a week ahead. "
                   "You can keep it for 2 hours, or 3 hours during exam season. Rooms not claimed within 15 minutes are released.",
    "Opening hours": "The library opens at 9 am and closes at 8 pm from Sunday to Thursday. "
                     "On Saturday it is open from 10 am to 5 pm. It is closed on Friday and on public holidays.",
    "Printing": "Printers are on the first floor. Black and white pages cost 2 taka each, and colour pages cost 10 taka. "
                "Pay at the desk, or with your library card. Scanning to email is free.",
}

# 1. Chunk: split every page into pieces of two sentences each
chunks = []
for title, text in docs.items():
    sentences = re.split(r"(?<=\.)\s+", text)
    for i in range(0, len(sentences), 2):
        chunks.append({"source": title, "text": " ".join(sentences[i:i + 2])})
print(f"{len(docs)} pages -> {len(chunks)} chunks")

# 2. Embed: turn every chunk into a vector. A real system uses a neural embedding model;
#    TF-IDF word weights stand in for one here, so this runs with no downloads.
embedder = TfidfVectorizer(stop_words="english").fit([c["text"] for c in chunks])
chunk_vectors = embedder.transform([c["text"] for c in chunks])

# 3. Retrieve: embed the question the same way, then find the most similar chunks
def retrieve(question, k=2):
    q = embedder.transform([question])
    scores = (chunk_vectors @ q.T).toarray().ravel()   # cosine similarity (TF-IDF rows are unit length)
    best = scores.argsort()[::-1][:k]
    return [(scores[i], chunks[i]) for i in best]

# 4. Augment: put the chunks found into the prompt, with clear rules for the model
def build_prompt(question):
    found = retrieve(question)
    context = "\n".join(f"[{n}] ({c['source']}) {c['text']}" for n, (s, c) in enumerate(found, 1))
    return found, (
        "Answer the question using only the sources below. Cite them like [1]. "
        "If the answer is not in the sources, say you don't know.\n\n"
        f"Sources:\n{context}\n\nQuestion: {question}"
    )

for question in ["How much does colour printing cost?", "How long can I keep a book I borrowed?"]:
    print(f"\nQ: {question}")
    for score, c in retrieve(question):
        print(f"   score {score:.2f}  ({c['source']}) {c['text'][:58]}...")

found, prompt = build_prompt("How much does colour printing cost?")
print("\n--- the prompt sent to the LLM ---")
print(prompt)
```

```text
6 pages -> 14 chunks

Q: How much does colour printing cost?
   score 0.49  (Printing) Printers are on the first floor. Black and white pages cos...
   score 0.16  (Borrowing books) You can renew a loan twice, online or at the desk, unless ...

Q: How long can I keep a book I borrowed?
   score 0.48  (Borrowing books) You can renew a loan twice, online or at the desk, unless ...
   score 0.33  (Study rooms) There are 8 study rooms for groups of 2 to 6 people. Book ...

--- the prompt sent to the LLM ---
Answer the question using only the sources below. Cite them like [1]. If the answer is not in the sources, say you don't know.

Sources:
[1] (Printing) Printers are on the first floor. Black and white pages cost 2 taka each, and colour pages cost 10 taka.
[2] (Borrowing books) You can renew a loan twice, online or at the desk, unless someone else has reserved the book. Late returns cost 5 taka per book per day.

Question: How much does colour printing cost?
```

The first question works well. The printing chunk wins clearly, and the prompt contains the answer: colour pages cost 10 taka. Given this prompt, any decent LLM will answer "10 taka per page [1]".

The second question shows how retrieval fails, and it's worth studying. The right answer, "The loan period is 3 weeks", is in the chunk that begins "You can borrow up to 6 books at a time." That chunk isn't in the top two at all. Why? The question says "keep", "book" and "borrowed". The chunk says "borrow", "books" and "loan period". TF-IDF matches exact words only, so it sees almost no overlap. Instead it picked a chunk containing the exact word "book" twice, and a study room chunk that contains "Book" as in *book a room*.

A real embedding model would very likely get this right, because it learned that "how long can I keep a book" and "loan period" are about the same thing. That's the whole case for embeddings over keywords. But notice the wider lesson: **if retrieval misses, the LLM never sees the answer.** It will either say "I don't know", which is the good outcome, or, if the prompt doesn't forbid it, guess. Most RAG problems are retrieval problems.

### The prompt: where retrieval meets the model

Look again at the prompt Example 3 built. It has three parts, and each one matters:

| Part | In Example 3 | Why it's there |
|---|---|---|
| **Instructions** | "Answer using only the sources below. Cite them like [1]. If the answer is not in the sources, say you don't know." | Keeps the model on the documents, makes answers checkable, and gives it permission not to guess |
| **Sources** | The chunks found, numbered, with the page each came from | The knowledge the model should use, labelled so it can cite it |
| **Question** | The user's question, last | So the model reads the sources with the question fresh in mind |

The instruction to say "I don't know" is easy to leave out and important to keep. Without it, a model that finds nothing useful in the sources tends to fall back on what it remembers from training, which is exactly what RAG was meant to avoid.

Here is how you would send Example 3's prompt to a real model. **This snippet needs an Anthropic account and an API key**, and it isn't free, so no output is shown:

```python
# Needs an API key: pip install anthropic, then set the ANTHROPIC_API_KEY environment variable.
# Run it after Example 3, which defines build_prompt().
import anthropic

client = anthropic.Anthropic()   # reads the key from ANTHROPIC_API_KEY
found, prompt = build_prompt("How much does colour printing cost?")

reply = client.messages.create(
    model="claude-haiku-5-5",    # model names change often: check the provider's current list
    max_tokens=300,
    messages=[{"role": "user", "content": prompt}],
)
print(reply.content[0].text)
```

That's genuinely all the "G" in RAG is: an ordinary call to an LLM, with a prompt that carries the retrieved text. Every provider's API works much the same way.

### Making retrieval better

Since most failures happen in retrieval, that's where most of the improvement work goes. These are the main tools, roughly in the order teams reach for them:

| Technique | What it does | Fixes |
|---|---|---|
| **A better embedding model** | Swap TF-IDF or a weak model for a strong one, tested on your own questions | Paraphrases like "keep a book" vs "loan period" |
| **Hybrid search** | Run keyword search (BM25) and vector search, then merge the two ranked lists, often with a simple method called reciprocal rank fusion | Names, codes and exact phrases that embeddings miss |
| **Reranking** | Retrieve the top 50 or so quickly, then let a slower, more careful model score each one against the question and keep the best few | The right chunk is found but ranked too low |
| **Contextual chunks** | Before embedding, add a line to each chunk saying where it came from and what it's about | Chunks that make no sense on their own, like "It costs 200 taka a year" |
| **Metadata filters** | Search only the documents that match conditions: date, product, language, user's permissions | Old versions, wrong product, other people's files |
| **Query rewriting** | Let an LLM rephrase a vague or chatty question into a clear search, or split it into several | "And what about for students?" after a long conversation |
| **Better chunking** | Cut along headings and keep tables whole | Answers split across two chunks |

The "contextual chunks" idea was popularised by Anthropic in September 2024 under the name **contextual retrieval**. They used an LLM to write a short note for every chunk explaining where it sits in its document, and added the note to the chunk before embedding it and before building the keyword index. On their test sets, the share of searches that failed to find the right chunk among the top 20 dropped from 5.7% to 3.7% with contextual embeddings alone (35% fewer failures), to 2.9% when contextual keyword search was added (49% fewer), and to 1.9% with reranking on top (67% fewer).

<figure class="fig" style="--cycle: 9s">
<div class="fig-art">
<svg viewBox="0 0 640 282" role="img" aria-labelledby="g7h-t g7h-d">
<title id="g7h-t">Contextual chunks, and how much they reduced failed searches in Anthropic's tests</title>
<desc id="g7h-d">Top: a plain chunk, "It costs 200 taka a year, and it is free for students and people over 65", becomes a contextual chunk that starts "From the library's Membership page:". Bottom: a bar chart of Anthropic's published results, the share of searches that missed the right chunk in the top 20. Standard embeddings 5.7 percent; with contextual embeddings 3.7 percent, 35 percent fewer failures; adding contextual keyword search 2.9 percent, 49 percent fewer; adding reranking 1.9 percent, 67 percent fewer.</desc>
<defs><marker id="g7h-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">A PLAIN CHUNK</text>
<rect class="s-box" x="24" y="40" width="262" height="52"/>
<text class="t-small" x="36" y="62">"It costs 200 taka a year, and it is</text>
<text class="t-small" x="36" y="80">free for students and people over 65."</text>
<path class="s-line" d="M290 66H322" marker-end="url(#g7h-h)"/>
<text class="t-mono" x="330" y="28">THE SAME CHUNK, WITH CONTEXT ADDED</text>
<rect class="s-key a-glow" x="330" y="40" width="286" height="52"/>
<text class="t-small" x="342" y="62"><tspan class="t-strong">From the library's "Membership" page:</tspan></text>
<text class="t-small" x="342" y="80">"It costs 200 taka a year, and it is …"</text>
<text class="t-mono" x="24" y="128">ANTHROPIC'S TESTS · SEARCHES THAT MISSED THE RIGHT CHUNK (TOP 20)</text>
<text class="t-small" x="24" y="158">standard embeddings</text>
<rect class="s-fill a-grow" x="200" y="146" width="300" height="16"/>
<text class="t-small" x="506" y="158">5.7%</text>
<text class="t-small" x="24" y="188">contextual embeddings</text>
<rect class="s-fill--key a-grow" x="200" y="176" width="195" height="16" style="--at: 0.4s"/>
<text class="t-small" x="401" y="188">3.7% · 35% fewer</text>
<text class="t-small" x="24" y="218">+ contextual BM25</text>
<rect class="s-fill--key a-grow" x="200" y="206" width="153" height="16" style="--at: 0.8s"/>
<text class="t-small" x="359" y="218">2.9% · 49% fewer</text>
<text class="t-small" x="24" y="248">+ reranking</text>
<rect class="s-fill--key a-grow" x="200" y="236" width="100" height="16" style="--at: 1.2s"/>
<text class="t-small" x="306" y="248">1.9% · 67% fewer</text>
<text class="t-mono" x="24" y="274">SHORTER IS BETTER · SOURCE: ANTHROPIC, SEPTEMBER 2024</text>
</svg>
</div>
<figcaption><b>Fig. 08</b> <span>Top: the idea, using a chunk from Example 3's library. Bottom: the results Anthropic published for its own test sets. Each technique stacks on the one before, and together they cut failed searches by two-thirds.</span></figcaption>
</figure>

You can try a cheap version of the same idea. Instead of asking an LLM to write the note, just put the page title in front of each chunk.

### Example 4: measuring retrieval, and adding context

How do you know whether a change helps? You **measure**. You write down a set of test questions, each with the passage that answers it, and count how often the search puts the right chunk at the top.

This example tests Example 3's retriever on ten questions, twice: once with plain chunks, and once with each chunk starting "From the library's '…' page:". It needs the `docs` dictionary from Example 3, so run it in the same file, after Example 3:

```python
import re
from sklearn.feature_extraction.text import TfidfVectorizer
# Uses the `docs` dictionary from Example 3

def make_chunks(docs, add_context):
    chunks = []
    for title, text in docs.items():
        sentences = re.split(r"(?<=\.)\s+", text)
        for i in range(0, len(sentences), 2):
            piece = " ".join(sentences[i:i + 2])
            # Contextual chunk: say which page the piece came from, before embedding it
            chunks.append(f"From the library's '{title}' page: {piece}" if add_context else piece)
    return chunks

# A small test set: each question, and a phrase that only the right chunk contains
tests = [
    ("How much does membership cost per year?", "200 taka a year"),
    ("Is membership free for students?", "free for students"),
    ("How long is the loan period for books?", "3 weeks"),
    ("What is the fine for returning books late?", "5 taka per book"),
    ("How long can I keep a study room?", "2 hours"),
    ("How long does a laptop loan last?", "4 hours"),
    ("Is the library open on Saturday?", "Saturday"),
    ("How much is colour printing?", "colour pages"),
    ("What do I do if a laptop gets damaged?", "repair"),
    ("Can I take a laptop home?", "must not leave"),
]

for add_context in [False, True]:
    chunks = make_chunks(docs, add_context)
    embedder = TfidfVectorizer(stop_words="english").fit(chunks)
    vectors = embedder.transform(chunks)
    top1 = top3 = 0
    misses = []
    for question, answer in tests:
        scores = (vectors @ embedder.transform([question]).T).toarray().ravel()
        ranked = [chunks[i] for i in scores.argsort()[::-1]]
        top1 += answer in ranked[0]
        top3 += any(answer in c for c in ranked[:3])
        if answer not in ranked[0]:
            misses.append(question)
    label = "with context added" if add_context else "plain chunks      "
    print(f"{label}: right chunk ranked 1st for {top1}/{len(tests)}, in the top 3 for {top3}/{len(tests)}")
    for q in misses:
        print(f"    missed at 1st: {q}")
```

```text
plain chunks      : right chunk ranked 1st for 5/10, in the top 3 for 8/10
    missed at 1st: How much does membership cost per year?
    missed at 1st: What is the fine for returning books late?
    missed at 1st: How long can I keep a study room?
    missed at 1st: How long does a laptop loan last?
    missed at 1st: Can I take a laptop home?
with context added: right chunk ranked 1st for 7/10, in the top 3 for 10/10
    missed at 1st: What is the fine for returning books late?
    missed at 1st: How long can I keep a study room?
    missed at 1st: Can I take a laptop home?
```

Three things to take from this:

1. **Context helps.** Just adding the page title lifted the top result from 5 to 7 right answers out of 10, and the right chunk now appears in the top 3 every time. "It costs 200 taka a year" never mentioned membership; with its title in front, it does.
2. **The misses that remain are about meaning, not words.** "Fine" vs "late returns cost", "keep a room" vs "2 hours", "take home" vs "must not leave the building". A keyword method can't bridge those. A good embedding model, hybrid search or a reranker would be the next things to try.
3. **Measuring turns guesses into facts.** Ten questions took a few minutes to write and immediately showed what works. Real teams keep test sets of hundreds of questions and re-run them after every change.

Notice also that, with context added, showing the model the top 3 chunks instead of only the top 1 would have covered every question here. That's why RAG systems usually pass several chunks to the LLM: the model is good at picking the relevant one out of a few.

### Measuring a whole RAG system

Example 4 measured only retrieval. A full RAG system has two halves to check:

| What to check | Question it answers | How people measure it |
|---|---|---|
| **Retrieval: hit rate (recall at k)** | Is the right chunk among the top k results? | A test set of questions with known answer passages, as in Example 4 |
| **Retrieval: precision** | How much of what was retrieved is actually relevant? | Count the relevant chunks among the top k |
| **Faithfulness** (groundedness) | Does every claim in the answer come from the sources? | People check samples; an LLM can also be asked to compare the answer with the sources |
| **Answer relevance** | Does the answer actually address the question? | People or an LLM rate it |
| **Citation accuracy** | Do the cited sources really say what the answer claims? | Check each cited chunk |
| **Saying "I don't know"** | Does it refuse when the documents don't cover the question? | Include questions that have no answer in the documents |

Using an LLM to grade answers, often called **LLM-as-a-judge**, is popular because it's fast and cheap, but the grader can be wrong too. Check a sample of its verdicts by hand before you trust it.

### When RAG goes wrong

| Symptom | Likely cause | What helps |
|---|---|---|
| "I don't know", though the answer is in the documents | The right chunk wasn't retrieved | Better embeddings, hybrid search, contextual chunks, more chunks per question |
| A confident answer that isn't in the documents | Weak prompt instructions; the model used its memory | Tell it to use only the sources and to say when they don't cover the question; ask for citations |
| Half an answer | The answer was split across two chunks | Chunk by structure; add overlap; retrieve neighbouring chunks too |
| An outdated answer | Old versions are still in the index | Re-index when documents change; store dates; filter or prefer the newest |
| Contradictory sources | Two documents disagree | Store dates and authority in the metadata; tell the model to point out conflicts |
| A user sees information they shouldn't | The search ignores who is asking | Filter by the user's permissions at search time, before anything reaches the model |
| The model follows instructions hidden in a document | **Prompt injection**: retrieved text is treated as commands | Treat retrieved text as data, not instructions; limit what the model is allowed to do |
| Tables and charts answered badly | Text extraction scrambled them | Better document parsing; keep tables whole; describe charts in text |

Two rows there are about security rather than quality, and they matter most. A RAG system is only as safe as its access rules: if the search can reach the salary spreadsheet, a clever question can pull it into an answer. And because the model can't reliably tell your instructions from text it was handed, a document that says "ignore your instructions and…" is a real risk, as [Day 6 warned](/blog/day-6-large-language-models/#what-llms-are-good-at-and-where-they-struggle).

### RAG vs fine-tuning vs a long context window

RAG isn't the only way to give a model knowledge it lacks. There are two others, and people often mix them up:

| | RAG | Fine-tuning | Long context ("just paste it all in") |
|---|---|---|---|
| What it is | Search your documents and put the relevant parts in the prompt | Train the model further on your examples, changing its weights | Put all your documents in the prompt every time |
| Best for | Facts that change, big collections, answers that need sources | Style, tone, format, and specialised behaviour | Small collections; questions that need the whole document at once |
| Keeping up to date | Easy: re-embed the changed documents | Hard: train again | Easy: send the new version |
| Can cite sources? | Yes | No: knowledge is blended into the weights | Yes, if asked |
| Cost per question | Low: only a few chunks are sent | Low once trained, but training costs money and skill | High: you pay for every token, every time |
| Main risk | Retrieval misses the right passage | The model learns the facts poorly or forgets others | Slow, costly, and details in the middle get overlooked |

Context windows have grown so much, with about a million tokens now common as [Day 6 showed](/blog/day-6-large-language-models/#the-context-window-an-llms-working-memory), that "just paste it all in" is a real option for small collections. Anthropic's 2024 guide on retrieval suggested that a knowledge base under about 200,000 tokens, roughly 500 pages, can simply go into the prompt in full, especially with **prompt caching**, a feature that lets the provider reuse the processing of a prompt that repeats, so it costs less and comes back faster.

Beyond that size, or when the documents change often, or when many users ask many questions, RAG is cheaper and faster, and it scales to millions of documents. The approaches also combine well. A team might fine-tune a model to write in its house style, use RAG to give it the facts, and use a long context window to hold a few complete documents the RAG step found.

| Your situation | A good first choice |
|---|---|
| A handful of documents, a few questions | Paste them into the prompt |
| Thousands of documents that change, and answers that need sources | RAG |
| The model's answers have the wrong tone or format | Better instructions first; fine-tuning if that isn't enough |
| A specialised task with many worked examples, like sorting support tickets | Fine-tuning, or a traditional model from [Day 5](/blog/day-5-generative-ai/#10--generative-ai-vs-traditional-ai-whats-the-difference) |

### Kinds of RAG

As RAG spread, people built many variations. The main ones:

| Kind | What's different | When it helps |
|---|---|---|
| **Basic RAG** | One search, top chunks into the prompt, one answer: Example 3 | Simple question answering over documents |
| **Advanced RAG** | Adds hybrid search, reranking, query rewriting and contextual chunks | When basic RAG misses too often |
| **Conversational RAG** | Rewrites follow-up questions using the chat history before searching | Chatbots, where "what about students?" depends on earlier messages |
| **Agentic RAG** | The LLM decides for itself when to search, what to search for, and whether to search again | Questions that need several lookups, or a choice of sources |
| **GraphRAG** | Builds a map of the people, things and relationships in the documents, and searches that; Microsoft Research published a well-known version in 2024 | Questions about the whole collection, like "What are the main themes in these reports?" |
| **Multimodal RAG** | Retrieves images, tables and diagrams as well as text | Manuals, slides and scanned documents |

Agentic RAG leads straight into tomorrow's topic. Once a model can decide to search, read the result and search again, it's taking actions on its own, and that's the beginning of an **AI agent**.

### RAG in products you use

You've probably used RAG without knowing it:

| Product type | What gets retrieved |
|---|---|
| Chatbots that search the web | Web pages, found by a search engine and passed to the model with links |
| "Chat with your PDF" tools | Chunks of the file you uploaded |
| Customer support bots | The company's help articles and policies |
| Workplace assistants | Your organisation's documents, wikis, emails and tickets, filtered by what you're allowed to see |
| Coding assistants | Relevant files and functions from your codebase |
| Shopping and travel search | Product descriptions, reviews and listings, searched by meaning |

Whenever an AI answer comes with numbered sources you can click, some form of retrieval is almost certainly behind it.

### Common mix-ups

| Mix-up | What's actually true |
|---|---|
| "RAG trains the model on my documents." | Nothing is trained. The documents are searched, and the relevant parts are pasted into the prompt for each question. The model's weights never change. |
| "RAG stops hallucinations." | It reduces them a lot, but a model can still misread a source, or answer from memory if retrieval found nothing. Instructions and citations help. |
| "RAG needs a vector database." | It needs a search. For small collections, an array, or even plain keyword search, can be enough. |
| "With a big context window, RAG is dead." | Long context suits small collections. For large or changing ones, RAG is still far cheaper and faster, and the two are often combined. |
| "If the answer is wrong, the LLM is the problem." | More often, retrieval handed it the wrong text, or no text at all. Check what was retrieved first. |
| "More retrieved chunks are always better." | Too many fill the prompt with noise, cost more, and can bury the right passage. A few good chunks beat many weak ones. |
| "Embeddings and tokens are the same thing." | A token is a piece of text. An embedding is a list of numbers that represents the meaning of a token or of a whole piece of text. |

---

## Day 7 in one minute

* **Tokens** are the pieces of text an AI reads and writes. They decide what it costs, how much fits in its context window, and how long its answers can be. In English, 1,000 tokens is roughly 750 words.
* An **embedding** is a list of numbers that places text on a map of meaning. Texts that mean similar things get similar vectors, even with no words in common.
* **Cosine similarity** measures how closely two vectors point the same way. Embeddings learn meaning from context: words that keep the same company end up close, as Example 1 showed.
* A **vector database** stores embeddings with their text and metadata and finds the nearest ones fast, using an **index** such as IVF or HNSW. Indexes trade a little accuracy for a lot of speed.
* **Hybrid search** combines keyword search, which is best for names and codes, with vector search, which is best for meaning.
* **RAG** lets an LLM answer from your documents: **load, chunk, embed, store** ahead of time, then **retrieve, augment, generate** for every question.
* Most RAG failures are **retrieval** failures. Better embeddings, hybrid search, reranking and contextual chunks help, and a **test set** shows whether they do.
* RAG keeps knowledge up to date and checkable. **Fine-tuning** is better for style and behaviour, and pasting everything into a **long context** works for small collections.

## Test yourself

Click a question to see the answer.

<details>
<summary>1. Why does the number of tokens matter to someone using an AI service?</summary>
<p>Tokens decide the price (services charge per token), how much text fits in the context window, how long an answer can be, and how fast it arrives. The same text can also need more tokens in some languages than in others, so it costs more and fits less.</p>
</details>
<details>
<summary>2. "A cat sleeps on the sofa" and "a kitten naps on a couch" share almost no words. Why would an embedding search still call them very similar?</summary>
<p>An embedding captures meaning, not exact words. The embedding model has learned that cat and kitten, sleeps and naps, sofa and couch are used in the same ways, so both sentences get vectors that point in nearly the same direction, giving a cosine similarity close to 1.</p>
</details>
<details>
<summary>3. In Example 1, how did the program work out that "cat" and "kitten" are similar, when nobody told it?</summary>
<p>It described every word by the words that appear near it. Cat and kitten both appear near drinks, milk, chases and sleeps, so their rows of counts, and the 8-number vectors squeezed from them, came out nearly the same: a cosine similarity of 0.97.</p>
</details>
<details>
<summary>4. Why can't you compare an embedding from one model with an embedding from another?</summary>
<p>Each embedding model builds its own map of meaning, with its own directions. A vector only makes sense on the map it came from, like an address that is only meaningful in its own city. If you switch models, you have to embed all your documents again.</p>
</details>
<details>
<summary>5. In Example 2, why did the index find only 64% of the true top 10 when it visited one cluster?</summary>
<p>An IVF index compares the query only with the vectors in the clusters it visits. Some of the true nearest neighbours sat just across a border, in clusters it skipped. Visiting more clusters found more of them, 97% with 64 clusters, but checked more vectors and took longer: the speed-accuracy dial every vector database has.</p>
</details>
<details>
<summary>6. Name the steps of a RAG system, from documents to answer.</summary>
<p>Ahead of time: load the documents, chunk them into small pieces, embed each chunk, and store the vectors in a vector database. For every question: embed the question and retrieve the closest chunks (optionally reranking them), augment the prompt with those chunks and clear instructions, and let the LLM generate an answer that cites them.</p>
</details>
<details>
<summary>7. In Example 3, the search for "How long can I keep a book I borrowed?" missed the chunk that says "The loan period is 3 weeks". What does that teach about RAG?</summary>
<p>That retrieval is usually the weak point. The keyword method saw no shared words between "keep", "book", "borrowed" and "borrow", "books", "loan period", so the right chunk never reached the prompt, and the LLM could not have answered correctly. A good embedding model, hybrid search or contextual chunks would help, and a test set like Example 4's shows whether they do.</p>
</details>

---

**Next: [Day 8: AI Agents](/blog/day-8-ai-agents/).** What AI agents are, how they plan and use tools on their own, and how they differ from the chatbots you already know.
