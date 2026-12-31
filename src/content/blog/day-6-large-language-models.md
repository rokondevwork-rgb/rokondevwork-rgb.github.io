---
title: "Day 6: Large Language Models — What LLMs Are, and How They Understand and Generate Human Language"
description: "What a large language model really is: a next-token predictor trained on trillions of words, what makes it 'large', how it is turned into a helpful assistant, and what its context window is, with a tiny character-level language model built in Python. Then a step-by-step tour of how models like ChatGPT read and write: tokens, embeddings, attention, Transformer layers and picking the next word, with a tokenizer, an attention calculation and a chat prompt built from scratch."
pubDate: 2026-12-30T09:00:00+06:00
category: ai-series
tags: ["AI", "Large Language Models", "LLM", "Transformers", "Beginners", "Python"]
draft: false
---

This is **Day 6** of the series. [Day 1](/blog/day-1-introduction-to-ai/) introduced AI and its history, [Day 2](/blog/day-2-understanding-ai/) showed how a model learns, [Day 3](/blog/day-3-machine-learning/) covered machine learning, [Day 4](/blog/day-4-deep-learning/) explained neural networks, and [Day 5](/blog/day-5-generative-ai/) introduced generative AI. Today is about the technology behind ChatGPT, Claude, Gemini and every other chatbot you've used: **large language models**.

1. [**What are large language models?**](#11--what-are-large-language-models-llms-a-complete-guide) What an LLM is, what makes it "large", how it becomes a helpful assistant, and what it can and can't do.
2. [**How do LLMs understand and generate language?**](#12--how-do-llms-like-chatgpt-understand-and-generate-human-language) A step-by-step tour of what happens between your question and the model's answer: tokens, embeddings, attention and the next-word pick.

There are four short Python examples that run as they are, and every output shown is real. Two use only Python itself, one needs NumPy (`pip install numpy`), and one needs NumPy and scikit-learn (`pip install numpy scikit-learn`). A fifth snippet shows how to stream an answer from a real model. That one needs an account and an API key, so no output is shown for it. You can skip all the code and still follow the whole day.

---

## 11 · What Are Large Language Models (LLMs)? A Complete Guide

A **large language model**, or **LLM**, is a very big neural network trained on a huge amount of text to do one job: **predict the next piece of text**. Everything else it does, from answering questions to writing code, grows out of that one skill.

You met the idea yesterday. [Day 5's first example](/blog/day-5-generative-ai/#the-smallest-possible-text-generator) was a generator that learned which word follows which in eight short sentences. An LLM does the same job. The difference is scale: it learns from trillions of words instead of eight sentences, it looks back over thousands of words instead of one, and it stores what it learned in billions of weights instead of a short list.

Let's take the name apart:

| Word | What it means |
|---|---|
| **Large** | Billions of weights (also called **parameters**), trained on trillions of words, using thousands of specialised chips for weeks or months |
| **Language** | It works with human language: text in many languages, and also programming code, which is a kind of language too |
| **Model** | A mathematical function with adjustable knobs, as in [Day 2](/blog/day-2-understanding-ai/#step-2-a-model-is-a-function-with-knobs). Text goes in, probabilities for the next piece of text come out |

### What a "language model" does

Before the word "large" came along, a **language model** just meant a program that gives probabilities to text. Give it "The capital of France is" and it tells you how likely each possible next word is. A good language model puts almost all its bets on "Paris".

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 256" role="img" aria-labelledby="g6a-t g6a-d">
<title id="g6a-t">An LLM gives every possible next token a probability</title>
<desc id="g6a-d">On the left, the text so far: "The capital of France is". An arrow leads into the model in the middle, which scores every token it knows. On the right, a bar chart of the chances for the next token: Paris 88 percent, a 4 percent, the 3 percent, known 2 percent, and all other tokens 3 percent. Below, the chosen token is added to the text, which now reads "The capital of France is Paris", and the model predicts again.</desc>
<defs><marker id="g6a-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">YOUR TEXT SO FAR</text>
<text class="t-mono" x="232" y="28">THE MODEL</text>
<text class="t-mono" x="380" y="28">CHANCES FOR THE NEXT TOKEN</text>
<rect class="s-box" x="24" y="60" width="180" height="56"/>
<text class="t-strong" x="36" y="84">The capital of</text>
<text class="t-strong" x="36" y="104">France is …</text>
<path class="s-line" d="M204 88H228" marker-end="url(#g6a-h)"/>
<rect class="s-key a-glow" x="232" y="48" width="120" height="80"/>
<text class="t-strong t-mid" x="292" y="84">LLM</text>
<text class="t-small t-mid" x="292" y="104">scores every token</text>
<path class="s-line" d="M352 88H376" marker-end="url(#g6a-h)"/>
<text class="t-small" x="380" y="59">Paris</text>
<rect class="s-fill--key a-grow" x="430" y="46" width="150" height="16" style="--at: 0.6s"/>
<text class="t-small" x="586" y="59">88%</text>
<text class="t-small" x="380" y="87">a</text>
<rect class="s-fill a-grow" x="430" y="74" width="7" height="16" style="--at: 0.8s"/>
<text class="t-small" x="443" y="87">4%</text>
<text class="t-small" x="380" y="115">the</text>
<rect class="s-fill a-grow" x="430" y="102" width="5" height="16" style="--at: 1s"/>
<text class="t-small" x="441" y="115">3%</text>
<text class="t-small" x="380" y="143">known</text>
<rect class="s-fill a-grow" x="430" y="130" width="3.5" height="16" style="--at: 1.2s"/>
<text class="t-small" x="440" y="143">2%</text>
<text class="t-small" x="380" y="171">others</text>
<rect class="s-fill a-grow" x="430" y="158" width="5" height="16" style="--at: 1.4s"/>
<text class="t-small" x="441" y="171">3%</text>
<path class="s-faint" d="M24 186H616"/>
<rect class="s-out a-glow" x="24" y="198" width="300" height="38" style="--at: 3s"/>
<text class="t-strong" x="36" y="222">The capital of France is Paris</text>
<path class="s-line s-dash" d="M505 176V217H332" marker-end="url(#g6a-h)"/>
<text class="t-mono" x="344" y="246">ADD THE PICK, THEN PREDICT AGAIN</text>
<path class="s-flow" pathLength="100" d="M204 88H430"/>
<path class="s-flow s-flow--back" pathLength="100" d="M505 176V217H324" style="--at: 2.4s"/>
</svg>
</div>
<figcaption><b>Fig. 01</b> <span>The core job of every LLM. The numbers here are illustrative, but the shape is typical: when the answer is a well-known fact, nearly all the probability goes to one token. The model then adds its pick to the text and predicts again.</span></figcaption>
</figure>

That's all an LLM does at its core: look at the text so far, score every possible next **token** (a word or a piece of a word, explained in [Part 12](#step-1-text-becomes-tokens)), pick one, add it, and repeat. A 500-word answer is 600 or so of these predictions in a row.

It sounds too simple to produce an essay or a working program. The trick is that predicting the next word *well* is extremely hard. To guess the next word of a physics textbook, a model has to have picked up some physics. To guess the next line of a Python program, it has to have picked up how Python works. To continue a polite email, it has to have picked up what polite sounds like. Next-word prediction, done at a huge scale, forces the model to absorb grammar, facts, styles and patterns of reasoning, because all of them help it guess better.

### A tiny language model in Python

Here is a language model you can train in a few seconds. It reads a short paragraph, one character at a time, and learns to predict the next character from the few before it. It uses a small neural network from scikit-learn, the same kind of network as [Day 4](/blog/day-4-deep-learning/#how-a-neural-network-works-step-by-step). We train three versions that look back 1, 3 and 6 characters, and test each on the last fifth of the text, which it never saw during training:

```python
import numpy as np
from sklearn.neural_network import MLPClassifier

text = ("the sun rises in the east and sets in the west. the moon shines at night "
        "and the stars shine with it. the cat sleeps in the sun and the dog sleeps in "
        "the shade. the rain falls on the hills and the rivers run to the sea. the birds "
        "sing in the morning and the owls call at night. the farmer plants the seeds and "
        "the seeds grow in the rain. the children play in the park and the parents sit "
        "in the shade. the wind blows over the sea and the boats sail to the east. the "
        "baker bakes the bread in the morning and the people eat it at night. the dog "
        "runs in the park and the cat sits on the wall. the sun shines on the sea and "
        "the fish swim in the shade of the boats. the owls sleep in the morning and the "
        "birds sleep at night. the rivers run in the rain and the hills grow green. ")

chars = sorted(set(text))
index = {c: i for i, c in enumerate(chars)}

def encode(window):
    """One-hot: each character becomes a row of 0s with a single 1, all rows joined."""
    x = np.zeros((len(window), len(chars)))
    for j, c in enumerate(window):
        x[j, index[c]] = 1
    return x.ravel()

def make_examples(text, context):
    """Every (previous `context` characters -> next character) pair in the text."""
    X = [encode(text[i - context:i]) for i in range(context, len(text))]
    y = [text[i] for i in range(context, len(text))]
    return np.array(X), np.array(y)

split = int(len(text) * 0.8)   # learn from the first 80%, test on the last 20%, which it never sees
models = {}
for context in [1, 3, 6]:
    X_train, y_train = make_examples(text[:split], context)
    X_test, y_test = make_examples(text[split - context:], context)
    model = MLPClassifier(hidden_layer_sizes=(64,), max_iter=1000, random_state=0)
    model.fit(X_train, y_train)
    models[context] = model
    print(f"looks back {context} character(s): right {model.score(X_test, y_test):.0%} of the time on unseen text")

def generate(model, context, start, length=60, seed=1):
    rng = np.random.default_rng(seed)
    out = start
    for _ in range(length):
        p = model.predict_proba([encode(out[-context:])])[0]   # chances for every possible next character
        out += rng.choice(model.classes_, p=p)                 # pick one, add it, repeat
    return out

print()
for context in [1, 6]:
    print(f"{context}-character model writes: {generate(models[context], context, 'the cat ')!r}")
```

```text
looks back 1 character(s): right 43% of the time on unseen text
looks back 3 character(s): right 69% of the time on unseen text
looks back 6 character(s): right 65% of the time on unseen text

1-character model writes: 'the cat suns pond thee pan in rune ilse slls s anin thee the t. thin'
6-character model writes: 'the cat slerps in the moon shines at night. the morning and the sun '
```

Three lessons hide in those few lines:

1. **More context helps a lot.** Looking back one character, the model guesses right 43% of the time and writes gibberish. Looking back three, it jumps to 69%.
2. **The 6-character model writes much better English.** "the moon shines at night" is real, if borrowed, and even the made-up word "slerps" is shaped like a real one.
3. **More context needs more data.** On unseen text, the 6-character model scored *lower* than the 3-character one. With only one paragraph to learn from, it memorised long patterns that didn't carry over, the [overfitting from Day 3](/blog/day-3-machine-learning/#what-makes-learning-go-wrong). Long context only pays off with a lot of training text and a big enough model to use it.

That third lesson is the whole story of LLMs in miniature. To look back over thousands of words and still generalise, you need a model with billions of weights and training text measured in trillions of words. That is what "large" buys.

| | Example 1's model | A modern LLM |
|---|---|---|
| Reads text as | Single characters | Tokens: words and pieces of words |
| Looks back | 1 to 6 characters | Hundreds of thousands of tokens, up to about a million in some models |
| Network | One hidden layer of 64 neurons | Dozens of Transformer layers, billions of weights |
| Training text | One paragraph | Trillions of tokens |
| Same basic job? | Yes: score every possible next piece, pick one, repeat | Yes |

### What makes it "large"?

Three things grow together: the number of **weights**, the amount of **training text**, and the **computing power** used to train it. Here is how a few well-documented models compare:

| Model | Year | Weights (parameters) | Training text |
|---|---|---|---|
| GPT-1 (OpenAI) | 2018 | 117 million | About 7,000 unpublished books |
| GPT-2 (OpenAI) | 2019 | 1.5 billion | About 40 GB of web pages |
| GPT-3 (OpenAI) | 2020 | 175 billion | About 300 billion tokens |
| Chinchilla (DeepMind) | 2022 | 70 billion | 1.4 trillion tokens |
| Llama 3 (Meta) | 2024 | Up to 405 billion | Over 15 trillion tokens |
| Today's leading models | 2026 | Mostly not published | Mostly not published |

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 322" role="img" aria-labelledby="g6b-t g6b-d">
<title id="g6b-t">How language models grew: weights and training text, on a log scale</title>
<desc id="g6b-d">Two bar charts on a logarithmic scale, where each step to the right is ten times bigger. Top, weights: GPT-1 in 2018 had 117 million, GPT-2 in 2019 had 1.5 billion, GPT-3 in 2020 had 175 billion, and Llama 3.1 in 2024 had 405 billion. Bottom, training text: GPT-3 used about 300 billion tokens, Chinchilla in 2022 used 1.4 trillion, and Llama 3 in 2024 used over 15 trillion. A note says the sizes of today's biggest models are mostly not published.</desc>
<text class="t-mono" x="24" y="28">WEIGHTS · LOG SCALE: EACH TICK IS ×10</text>
<path class="s-faint" d="M150 38V142M220 38V142M290 38V142M360 38V142M430 38V142"/>
<text class="t-small" x="24" y="58">GPT-1 · 2018</text>
<rect class="s-fill a-grow" x="150" y="46" width="75" height="16"/>
<text class="t-small" x="231" y="58">117 million</text>
<text class="t-small" x="24" y="84">GPT-2 · 2019</text>
<rect class="s-fill a-grow" x="150" y="72" width="153" height="16" style="--at: 0.3s"/>
<text class="t-small" x="309" y="84">1.5 billion</text>
<text class="t-small" x="24" y="110">GPT-3 · 2020</text>
<rect class="s-fill a-grow" x="150" y="98" width="297" height="16" style="--at: 0.6s"/>
<text class="t-small" x="453" y="110">175 billion</text>
<text class="t-small" x="24" y="136">Llama 3.1 · 2024</text>
<rect class="s-fill--key a-grow" x="150" y="124" width="323" height="16" style="--at: 0.9s"/>
<text class="t-small" x="479" y="136">405 billion</text>
<text class="t-mono" x="24" y="176">TRAINING TEXT, IN TOKENS · SAME KIND OF SCALE</text>
<path class="s-faint" d="M150 186V264M250 186V264M350 186V264M450 186V264"/>
<text class="t-small" x="24" y="206">GPT-3 · 2020</text>
<rect class="s-fill a-grow" x="150" y="194" width="148" height="16" style="--at: 1.4s"/>
<text class="t-small" x="304" y="206">about 300 billion</text>
<text class="t-small" x="24" y="232">Chinchilla · 2022</text>
<rect class="s-fill a-grow" x="150" y="220" width="215" height="16" style="--at: 1.7s"/>
<text class="t-small" x="371" y="232">1.4 trillion</text>
<text class="t-small" x="24" y="258">Llama 3 · 2024</text>
<rect class="s-fill--key a-grow" x="150" y="246" width="318" height="16" style="--at: 2s"/>
<text class="t-small" x="474" y="258">over 15 trillion</text>
<text class="t-mono" x="24" y="300">TODAY'S BIGGEST MODELS: SIZES MOSTLY NOT PUBLISHED</text>
</svg>
</div>
<figcaption><b>Fig. 02</b> <span>Because the numbers grow so fast, each tick on these charts is ten times the one before. From GPT-1 to Llama 3.1, the number of weights grew more than 3,000 times in six years. Training text grew even faster.</span></figcaption>
</figure>

Why keep growing? In 2020, researchers at OpenAI found that a language model's errors fall smoothly and predictably as you add weights, data and computing power. These relationships are called **scaling laws**. In 2022, DeepMind's **Chinchilla** paper refined them: many models of the time were too big for the amount of text they had been trained on. For the best result from a fixed budget, the paper suggested roughly **20 training tokens for every weight**. Chinchilla, with 70 billion weights and 1.4 trillion tokens, beat much larger models.

Since then, many models have been trained on far more text than that rule suggests. A smaller model trained for longer is cheaper to *run*, and a model that answers millions of questions a day spends far more on running than on training.

A useful way to picture the size: a model with 70 billion weights, stored at 2 bytes per weight, needs about 140 GB of memory just to load. That's why the biggest models run in data centres, and why you can run only small ones on a laptop or phone.

### How an LLM is built: three stages

A model trained only to predict the next token is called a **base model**. It's knowledgeable but not yet helpful. Ask it a question and it might continue with more questions, because that's what often follows a question on the web. [Day 5 introduced](/blog/day-5-generative-ai/#pre-training-then-teaching-it-to-help) the three stages that turn it into an assistant. Here they are in more detail:

<figure class="fig" style="--cycle: 9s">
<div class="fig-art">
<svg viewBox="0 0 640 244" role="img" aria-labelledby="g6c-t g6c-d">
<title id="g6c-t">Three training stages, and how each one answers the same question</title>
<desc id="g6c-d">Three boxes in a row joined by arrows. Stage 1, pre-training: predict the next token over trillions of tokens. Stage 2, instruction tuning: learn from examples of good questions and answers. Stage 3, feedback tuning: learn which answers people prefer. Below each box is how a model at that stage might answer "What is the capital of France?". After stage 1 it continues the pattern: "What is the capital of Germany? What is…". After stage 2: "The capital of France is Paris." After stage 3: "Paris. Want a few facts about the city?"</desc>
<defs><marker id="g6c-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">HOW A BASE MODEL BECOMES AN ASSISTANT</text>
<rect class="s-box a-glow" x="24" y="44" width="180" height="78"/>
<text class="t-strong" x="36" y="68">1 · Pre-training</text>
<text class="t-small" x="36" y="90">predict the next token</text>
<text class="t-small" x="36" y="108">over trillions of tokens</text>
<rect class="s-box a-glow" x="230" y="44" width="180" height="78" style="--at: 2s"/>
<text class="t-strong" x="242" y="68">2 · Instruction tuning</text>
<text class="t-small" x="242" y="90">learn from examples of</text>
<text class="t-small" x="242" y="108">good questions and answers</text>
<rect class="s-key a-glow" x="436" y="44" width="180" height="78" style="--at: 4s"/>
<text class="t-strong" x="448" y="68">3 · Feedback tuning</text>
<text class="t-small" x="448" y="90">learn which answers</text>
<text class="t-small" x="448" y="108">people prefer</text>
<path class="s-line" d="M204 83H226" marker-end="url(#g6c-h)"/>
<path class="s-line" d="M410 83H432" marker-end="url(#g6c-h)"/>
<text class="t-mono" x="24" y="152">ASKED "WHAT IS THE CAPITAL OF FRANCE?", IT MIGHT SAY</text>
<rect class="s-out a-glow" x="24" y="164" width="180" height="56" style="--at: 1s"/>
<text class="t-small" x="36" y="187">"What is the capital of</text>
<text class="t-small" x="36" y="205">Germany? What is …"</text>
<rect class="s-out a-glow" x="230" y="164" width="180" height="56" style="--at: 3s"/>
<text class="t-small" x="242" y="187">"The capital of France</text>
<text class="t-small" x="242" y="205">is Paris."</text>
<rect class="s-out a-glow" x="436" y="164" width="180" height="56" style="--at: 5s"/>
<text class="t-small" x="448" y="187">"Paris. Want a few facts</text>
<text class="t-small" x="448" y="205">about the city?"</text>
<path class="s-flow" pathLength="100" d="M24 83H616"/>
<text class="t-mono" x="24" y="238">KNOWLEDGE COMES FROM STAGE 1 · MANNERS FROM STAGES 2 AND 3</text>
</svg>
</div>
<figcaption><b>Fig. 03</b> <span>The answers are illustrative. A base model treats your question as text to continue. Instruction tuning teaches it to answer; feedback tuning teaches it which answers are most helpful, honest and safe.</span></figcaption>
</figure>

| Stage | What happens | Data | Cost |
|---|---|---|---|
| **1. Pre-training** | The model reads text and predicts each next token, over and over. Its weights are nudged after every batch by [gradient descent](/blog/day-4-deep-learning/#how-a-network-trains-itself) | Trillions of tokens of web pages, books, code, papers and more, filtered for quality | By far the biggest: weeks or months on thousands of chips |
| **2. Instruction tuning** (also called supervised fine-tuning) | The model is trained on examples of an instruction paired with a good response | Tens of thousands to millions of examples, many written or checked by people | Much smaller |
| **3. Feedback tuning** | People (or a set of written principles) compare several answers; the model learns to prefer the better ones. The best-known method is **RLHF**, reinforcement learning from human feedback | Comparisons like "answer A is better than answer B" | Small to medium |

Stage 1 is **self-supervised**: no one labels anything, because the text supplies its own answers. Each next token is the right answer for the tokens before it. That's why it can use so much data. Stages 2 and 3 are where [Day 3's supervised and reinforcement learning](/blog/day-3-machine-learning/#how-chatgpt-style-models-combine-them) come in.

The later stages matter more than their size suggests. In OpenAI's 2022 **InstructGPT** paper, people preferred the answers of a 1.3-billion-weight model after stages 2 and 3 over those of the 175-billion-weight GPT-3, which had only had stage 1.

Many recent models add a fourth step: **reasoning training**. The model is given problems with checkable answers, such as maths problems or programming tasks with tests, and rewarded when its final answer is right. Over time it learns to write out a long chain of working steps before it answers. More on these **reasoning models** [below](#reasoning-models-thinking-before-answering).

### A short history of language models

| Year | Milestone | Why it mattered |
|---|---|---|
| 1948 | Claude Shannon predicts English text letter by letter and word by word | The first statistical language model |
| 1980s–2000s | **N-gram** models, counting short runs of words | Powered speech recognition and early machine translation |
| 2003 | Yoshua Bengio's team trains a **neural** language model | Words were represented by learned vectors instead of counts |
| 2013 | **Word2vec** | Showed that word vectors capture meaning (Part 12 explains [embeddings](#step-2-tokens-become-vectors)) |
| 2014–2016 | Recurrent networks (RNNs and LSTMs), and the first **attention** mechanism | Machine translation took a big leap; Google Translate switched to neural networks in 2016 |
| 2017 | The **Transformer**, from the paper "Attention Is All You Need" | Attention alone, no recurrence: it trains fast on many chips at once. Every major LLM since is built on it |
| 2018 | **GPT-1** and Google's **BERT** | Pre-train once on lots of text, then adapt to many tasks |
| 2020 | **GPT-3** and the scaling laws | A model big enough to do new tasks from a few examples in the prompt |
| 2022 | **InstructGPT**, then **ChatGPT** on 30 November | Instruction and feedback tuning made LLMs helpful; ChatGPT brought them to the public |
| 2023 | GPT-4, Claude, Llama, and models that read images | LLMs got much stronger, and open-weight models spread |
| 2024 | **Reasoning models**, starting with OpenAI's o1 in September | Models that work through a problem step by step before answering |
| 2025 | DeepSeek-R1 and others release open-weight reasoning models; agents spread | Strong reasoning became widely available; LLMs started using tools and carrying out tasks |
| 2026 | Context windows of a million tokens become common | Most Claude models and many Gemini models can read about a million tokens at once |

By February 2026, OpenAI said ChatGPT had about **900 million weekly users**. Day 1's history has [more on the years since 2018](/blog/day-1-introduction-to-ai/#2018today-the-age-of-generative-ai).

### Kinds of LLMs

LLMs come in several flavours, and a single model family often comes in several of them:

| Kind | What it means | Examples |
|---|---|---|
| **Base model** | Pre-trained only; continues text | Released mainly for researchers and developers to fine-tune |
| **Instruct or chat model** | Tuned to follow instructions and hold a conversation | What you talk to in any chatbot app |
| **Reasoning model** | Trained to think through problems step by step before answering, often with a setting for how long to think | Available from most major providers, often as a mode of their main model |
| **Multimodal model** | Reads images (and sometimes audio or video) as well as text | Most leading models today: you can show them a photo or a chart |
| **Closed model** | Weights kept private; you use it through an app or a paid API | OpenAI's **GPT** models, Anthropic's **Claude**, Google's **Gemini** |
| **Open-weight model** | Weights published; anyone can download, run and fine-tune it, within its licence | Meta's **Llama**, Alibaba's **Qwen**, **DeepSeek**, **Mistral**, Google's **Gemma** |
| **Small model** | A few billion weights or fewer, built to be cheap and fast | Runs on a laptop or phone; good for simple, high-volume tasks |

Model names and versions change every few months, so this post names families rather than versions. If you need a specific model, check the provider's current list.

**Open-weight** is not quite the same as **open source**. Most open-weight models publish the trained weights but not the training data or the full recipe, and their licences vary. You can run them, but you couldn't rebuild them from scratch.

Many large models today are also **mixture-of-experts** (MoE) models. Instead of one giant block, each layer has many smaller "expert" blocks, and for every token a small router picks just a few of them. The model may have hundreds of billions of weights in total, but only a fraction of them work on any one token, which makes it cheaper to run.

### The context window: an LLM's working memory

The **context window** is the amount of text the model can see at once, measured in tokens. Everything counts toward it: the hidden instructions from the app (the **system prompt**), the whole conversation so far, any documents you pasted in, and the answer the model is writing.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 222" role="img" aria-labelledby="g6d-t g6d-d">
<title id="g6d-t">What fills a context window</title>
<desc id="g6d-d">A long strip represents the context window. From left to right it holds: the system prompt, the chat so far, a pasted file, your question and the answer being written. To the left of the window, the oldest part of the chat has fallen out of the window and is forgotten. Notes underneath say everything is measured in tokens, and that one million tokens is roughly eight average novels, by Google's estimate.</desc>
<defs><marker id="g6d-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="140" y="28">THE CONTEXT WINDOW: EVERYTHING THE MODEL SEES AT ONCE</text>
<rect class="s-box s-dash" x="24" y="52" width="96" height="56"/>
<text class="t-small" x="34" y="76">oldest chat</text>
<text class="t-small" x="34" y="94">messages</text>
<path class="s-line" d="M136 40V120M136 40H616V120H136"/>
<rect class="s-key a-glow" x="142" y="52" width="70" height="56"/>
<text class="t-small" x="150" y="76">system</text>
<text class="t-small" x="150" y="94">prompt</text>
<rect class="s-box a-glow" x="216" y="52" width="116" height="56" style="--at: 1s"/>
<text class="t-small" x="226" y="76">the chat</text>
<text class="t-small" x="226" y="94">so far</text>
<rect class="s-box a-glow" x="336" y="52" width="130" height="56" style="--at: 2s"/>
<text class="t-small" x="346" y="76">a pasted file</text>
<text class="t-small" x="346" y="94">or web page</text>
<rect class="s-box a-glow" x="470" y="52" width="68" height="56" style="--at: 3s"/>
<text class="t-small" x="478" y="76">your</text>
<text class="t-small" x="478" y="94">question</text>
<rect class="s-out a-glow" x="542" y="52" width="68" height="56" style="--at: 4s"/>
<text class="t-small" x="550" y="76">the</text>
<text class="t-small" x="550" y="94">answer</text>
<path class="s-line s-dash" d="M136 80H124" marker-end="url(#g6d-h)"/>
<text class="t-mono" x="24" y="140">FALLS OUT:</text>
<text class="t-mono" x="24" y="156">FORGOTTEN</text>
<path class="s-flow" pathLength="100" d="M142 80H610"/>
<path class="s-faint" d="M24 180H616"/>
<text class="t-small" x="140" y="146">All measured in tokens. Some models fit about 200,000 tokens;</text>
<text class="t-small" x="140" y="164">many now fit about a million.</text>
<text class="t-small" x="24" y="204">Google's rough guide: 1 million tokens is about 8 average novels, or 50,000 lines of code.</text>
</svg>
</div>
<figcaption><b>Fig. 04</b> <span>The model has no memory between requests. Each time, the app sends the whole conversation again, and when it gets too long the oldest parts are dropped or summarised. Example 4, below, shows this in code.</span></figcaption>
</figure>

Context windows have grown fast. GPT-3 in 2020 could see about 2,000 tokens, a few pages. As of late 2026, Anthropic's documentation says most Claude models have a window of a million tokens, and Google says many Gemini models have one million or more. Google's rough guide is that a million tokens is about eight average novels, or 50,000 lines of code.

Bigger isn't automatically better, though:

* **Attention fades over long inputs.** Research has found that models use information at the start and end of a long input better than information buried in the middle. Anthropic's documentation warns that as the token count grows, accuracy and recall degrade, which it calls **context rot**.
* **Longer means slower and costlier.** You pay for every token you send, each time you send it.
* **It's not long-term memory.** When the conversation ends, the model forgets it. Apps that "remember" you store notes and paste them back into the context window next time.

So a good habit is to give the model what it needs, and not much more. Day 7's topic, **RAG**, is about finding just the right pieces of a large collection of documents and putting only those in the window.

### What LLMs are good at, and where they struggle

| Good at | Why |
|---|---|
| Writing, rewriting and summarising | That's what predicting text trains directly |
| Translation | It has seen the same ideas written in many languages |
| Explaining at any level | It has read explanations for children and for experts |
| Writing and explaining code | Code is text with strict, repetitive patterns |
| Pulling facts out of messy text | Turning an email into a table, or a form into JSON |
| Brainstorming | It can produce many varied options quickly |
| Following a format | "Answer in three bullet points" is easy for it |

| Struggles with | Why | What helps |
|---|---|---|
| **Hallucinations**: confident, false statements | It's trained to produce likely text, not checked text. When it doesn't know, a fluent guess is still likely-sounding | Give it trusted documents (RAG); ask for sources; check anything important |
| **Recent events** | It only knows its training data, up to a cut-off date | Tools that let it search the web |
| **Exact arithmetic and counting** | It sees tokens, not digits or letters, and predicts answers instead of calculating them | Let it use a calculator or write and run code |
| **Very long or complex inputs** | See context rot, above | Give it only what it needs; break big jobs into steps |
| **Consistency** | Sampling adds randomness ([Day 5's temperature](/blog/day-5-generative-ai/#how-ai-generates-text)) | Lower temperature; check important answers twice |
| **Bias** | It absorbs the patterns in its data, unfair ones included | Careful training, testing and human review |
| **Prompt injection** | It can't reliably tell your instructions from instructions hidden in a web page or document it reads | Treat what it reads as untrusted; limit what it's allowed to do |

### Myths and facts

| Myth | Fact |
|---|---|
| "An LLM is a database of facts." | It stores patterns in its weights, not records. It reconstructs facts each time, which is why it can get them slightly wrong. |
| "It searches the internet for each answer." | Only if the app gives it a search tool. Otherwise it answers from what it learned in training. |
| "It remembers our past chats." | The model itself doesn't. Some apps save notes and feed them back in, inside the context window. |
| "Bigger is always better." | Bigger models know more, but a smaller, well-trained model is often good enough and much cheaper and faster. |
| "It's just autocomplete, so it can't do anything clever." | The *training goal* is next-token prediction, but doing that well requires learning grammar, facts and patterns of reasoning. Simple goal, rich result. |
| "LLMs only work in English." | They work in many languages, though usually best in the ones most common in their training data. |
| "Open-weight means open source." | Usually only the weights are published, not the training data or the full recipe. |

### Key words from Part 11

| Word | Meaning |
|---|---|
| **LLM** | A large neural network trained on huge amounts of text to predict the next token |
| **Token** | A word or piece of a word: the unit an LLM reads and writes |
| **Parameters (weights)** | The numbers inside the model that training adjusts. Modern LLMs have billions |
| **Base model** | A model after pre-training only; it continues text |
| **Instruction tuning** | Training on examples of instructions and good answers |
| **RLHF** | Reinforcement learning from human feedback: learning which answers people prefer |
| **Context window** | How many tokens the model can see at once |
| **Hallucination** | A fluent, confident answer that is false |
| **Open-weight** | A model whose trained weights anyone can download |

---

## 12 · How Do LLMs Like ChatGPT Understand and Generate Human Language?

You type "Why is the sky blue?" and, a moment later, a clear answer streams onto your screen. Here is what happens in between, step by step.

### The whole journey at a glance

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 268" role="img" aria-labelledby="g6e-t g6e-d">
<title id="g6e-t">What happens inside an LLM, from your text to the next token</title>
<desc id="g6e-d">Five boxes in a row. Step 1, text: "The cat sat on the". Step 2, tokens: the text is split into pieces. Step 3, vectors: each token becomes a list of numbers. Step 4, Transformer layers, repeated many times, each with attention and a feed-forward network. Step 5, chances for every possible next token, such as mat 61 percent and floor 12 percent. Below, a box says: pick one token and add it to the text. An arrow loops back from there to step 1, to repeat for every token of the answer.</desc>
<defs><marker id="g6e-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="34">1 TEXT</text>
<text class="t-mono" x="146" y="34">2 TOKENS</text>
<text class="t-mono" x="268" y="34">3 VECTORS</text>
<text class="t-mono" x="390" y="34">4 LAYERS ×N</text>
<text class="t-mono" x="512" y="34">5 CHANCES</text>
<rect class="s-box a-glow" x="24" y="46" width="104" height="74"/>
<text class="t-small" x="34" y="72">"The cat sat</text>
<text class="t-small" x="34" y="90">on the"</text>
<rect class="s-box a-glow" x="146" y="46" width="104" height="74" style="--at: 1s"/>
<text class="t-small" x="156" y="72">The | cat | sat</text>
<text class="t-small" x="156" y="90">| on | the</text>
<rect class="s-box a-glow" x="268" y="46" width="104" height="74" style="--at: 2s"/>
<text class="t-small" x="278" y="72">a list of</text>
<text class="t-small" x="278" y="90">numbers for</text>
<text class="t-small" x="278" y="108">each token</text>
<rect class="s-key a-glow" x="390" y="46" width="104" height="74" style="--at: 3s"/>
<text class="t-small" x="400" y="72">attention +</text>
<text class="t-small" x="400" y="90">feed-forward,</text>
<text class="t-small" x="400" y="108">many times</text>
<rect class="s-box a-glow" x="512" y="46" width="104" height="74" style="--at: 4s"/>
<text class="t-small" x="522" y="72">mat 61%</text>
<text class="t-small" x="522" y="90">floor 12%</text>
<text class="t-small" x="522" y="108">sofa 7% …</text>
<path class="s-line" d="M128 83H142" marker-end="url(#g6e-h)"/>
<path class="s-line" d="M250 83H264" marker-end="url(#g6e-h)"/>
<path class="s-line" d="M372 83H386" marker-end="url(#g6e-h)"/>
<path class="s-line" d="M494 83H508" marker-end="url(#g6e-h)"/>
<path class="s-line" d="M564 120V160" marker-end="url(#g6e-h)"/>
<rect class="s-out a-glow" x="390" y="164" width="226" height="48" style="--at: 5s"/>
<text class="t-strong" x="402" y="186">Pick one: "mat"</text>
<text class="t-small" x="402" y="203">add it to the text</text>
<path class="s-line s-dash" d="M390 188H76V124" marker-end="url(#g6e-h)"/>
<text class="t-small" x="96" y="180">then run the whole thing again</text>
<path class="s-flow" pathLength="100" d="M24 83H564V188"/>
<path class="s-flow s-flow--back" pathLength="100" d="M390 188H76V120" style="--at: 5.4s"/>
<text class="t-mono" x="24" y="250">ONE PASS PER TOKEN · A 600-TOKEN ANSWER IS 600 PASSES</text>
</svg>
</div>
<figcaption><b>Fig. 05</b> <span>The five steps covered below. Step 4 is where the model works out what the text means; the other steps translate between text and numbers. The probabilities are illustrative.</span></figcaption>
</figure>

| Step | What happens | Analogy |
|---|---|---|
| 1. Text | Your message, plus the conversation so far | The letter you hand in |
| 2. Tokens | The text is chopped into known pieces | Splitting a sentence into syllables |
| 3. Vectors | Each piece becomes a list of numbers that captures its meaning | Looking up each piece in a dictionary of meanings |
| 4. Layers | Dozens of layers let every token gather meaning from the others | A group of readers passing notes until everyone understands the sentence |
| 5. Next token | The model scores every possible next token, and one is picked | Saying the next word |

### Step 1: text becomes tokens

A model can't read letters. As [Day 2 showed](/blog/day-2-understanding-ai/#step-1-everything-becomes-numbers), everything has to become numbers first. The first step is the **tokenizer**, which chops text into pieces from a fixed vocabulary, usually somewhere between about 30,000 and a few hundred thousand pieces. Each piece has an ID number.

Why not just use whole words? There are too many of them, including names, typos and new words like "unfriended". Why not single letters? Then every sentence becomes very long, and the model has to work much harder to see words. Tokens are the compromise: common words get a single token, and rare words are built from a few pieces.

Most tokenizers learn their vocabulary with a method called **byte-pair encoding** (BPE). Start with single characters. Find the pair of neighbours that appears most often and glue it into a new piece. Repeat until the vocabulary is the size you want. Here's a complete version in a few lines of Python:

```python
from collections import Counter

text = "low lower lowest slow slower slowest new newer newest"

# Start with every word split into single characters, plus an end-of-word mark "_"
words = [list(w) + ["_"] for w in text.split()]

def most_common_pair(words):
    pairs = Counter()
    for w in words:
        pairs.update(zip(w, w[1:]))
    return pairs.most_common(1)[0]

def merge(words, pair):
    a, b = pair
    merged = []
    for w in words:
        out, i = [], 0
        while i < len(w):
            if i + 1 < len(w) and w[i] == a and w[i + 1] == b:
                out.append(a + b)
                i += 2
            else:
                out.append(w[i])
                i += 1
        merged.append(out)
    return merged

# Learn 8 merges: each time, glue together the pair of pieces seen most often
merges = []
for step in range(1, 9):
    pair, count = most_common_pair(words)
    merges.append(pair)
    words = merge(words, pair)
    print(f"merge {step}: {pair[0]!r} + {pair[1]!r} -> {pair[0] + pair[1]!r}  (seen {count} times)")

# Now split new words, ones that were never in the training text, using the learned merges
def tokenize(word):
    pieces = [list(word) + ["_"]]
    for pair in merges:
        pieces = merge(pieces, pair)
    return pieces[0]

for word in ["lowest", "slowly", "newest", "lowness"]:
    print(f"{word:8} -> {tokenize(word)}")
```

```text
merge 1: 'l' + 'o' -> 'lo'  (seen 6 times)
merge 2: 'lo' + 'w' -> 'low'  (seen 6 times)
merge 3: 'low' + 'e' -> 'lowe'  (seen 4 times)
merge 4: 'r' + '_' -> 'r_'  (seen 3 times)
merge 5: 's' + 't' -> 'st'  (seen 3 times)
merge 6: 'st' + '_' -> 'st_'  (seen 3 times)
merge 7: 'n' + 'e' -> 'ne'  (seen 3 times)
merge 8: 'ne' + 'w' -> 'new'  (seen 3 times)
lowest   -> ['lowe', 'st_']
slowly   -> ['s', 'low', 'l', 'y', '_']
newest   -> ['new', 'e', 'st_']
lowness  -> ['low', 'ne', 's', 's', '_']
```

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="g6f-t g6f-d">
<title id="g6f-t">The merges learned in Example 2, and how they split new words</title>
<desc id="g6f-d">On the left, the eight merges from Example 2's real output, in order: l plus o makes lo, lo plus w makes low, low plus e makes lowe, r plus end mark, s plus t makes st, st plus end mark, n plus e makes ne, ne plus w makes new. On the right, four words split into pieces with those merges: lowest becomes lowe and st-end; slowly becomes s, low, l, y and end; newest becomes new, e and st-end; lowness becomes low, ne, s, s and end. Slowly and lowness never appeared in the training text.</desc>
<text class="t-mono" x="24" y="28">MERGES, IN ORDER</text>
<text class="t-small" x="24" y="56">1 · l + o → lo</text>
<text class="t-small" x="24" y="80">2 · lo + w → low</text>
<text class="t-small" x="24" y="104">3 · low + e → lowe</text>
<text class="t-small" x="24" y="128">4 · r + _ → r_</text>
<text class="t-small" x="24" y="152">5 · s + t → st</text>
<text class="t-small" x="24" y="176">6 · st + _ → st_</text>
<text class="t-small" x="24" y="200">7 · n + e → ne</text>
<text class="t-small" x="24" y="224">8 · ne + w → new</text>
<path class="s-faint" d="M200 20V240"/>
<text class="t-mono" x="224" y="28">NEW WORDS, SPLIT INTO TOKENS</text>
<text class="t-strong" x="224" y="68">lowest</text>
<rect class="s-key a-glow" x="320" y="50" width="48" height="26"/>
<text class="t-small t-mid" x="344" y="68">lowe</text>
<rect class="s-key a-glow" x="372" y="50" width="40" height="26"/>
<text class="t-small t-mid" x="392" y="68">st_</text>
<text class="t-strong" x="224" y="116">slowly</text>
<rect class="s-box a-glow" x="320" y="98" width="26" height="26" style="--at: 1.5s"/>
<text class="t-small t-mid" x="333" y="116">s</text>
<rect class="s-key a-glow" x="350" y="98" width="40" height="26" style="--at: 1.5s"/>
<text class="t-small t-mid" x="370" y="116">low</text>
<rect class="s-box a-glow" x="394" y="98" width="26" height="26" style="--at: 1.5s"/>
<text class="t-small t-mid" x="407" y="116">l</text>
<rect class="s-box a-glow" x="424" y="98" width="26" height="26" style="--at: 1.5s"/>
<text class="t-small t-mid" x="437" y="116">y</text>
<rect class="s-box a-glow" x="454" y="98" width="26" height="26" style="--at: 1.5s"/>
<text class="t-small t-mid" x="467" y="116">_</text>
<text class="t-strong" x="224" y="164">newest</text>
<rect class="s-key a-glow" x="320" y="146" width="40" height="26" style="--at: 3s"/>
<text class="t-small t-mid" x="340" y="164">new</text>
<rect class="s-box a-glow" x="364" y="146" width="26" height="26" style="--at: 3s"/>
<text class="t-small t-mid" x="377" y="164">e</text>
<rect class="s-key a-glow" x="394" y="146" width="40" height="26" style="--at: 3s"/>
<text class="t-small t-mid" x="414" y="164">st_</text>
<text class="t-strong" x="224" y="212">lowness</text>
<rect class="s-key a-glow" x="320" y="194" width="40" height="26" style="--at: 4.5s"/>
<text class="t-small t-mid" x="340" y="212">low</text>
<rect class="s-key a-glow" x="364" y="194" width="32" height="26" style="--at: 4.5s"/>
<text class="t-small t-mid" x="380" y="212">ne</text>
<rect class="s-box a-glow" x="400" y="194" width="26" height="26" style="--at: 4.5s"/>
<text class="t-small t-mid" x="413" y="212">s</text>
<rect class="s-box a-glow" x="430" y="194" width="26" height="26" style="--at: 4.5s"/>
<text class="t-small t-mid" x="443" y="212">s</text>
<rect class="s-box a-glow" x="460" y="194" width="26" height="26" style="--at: 4.5s"/>
<text class="t-small t-mid" x="473" y="212">_</text>
<text class="t-small" x="500" y="116">never seen</text>
<text class="t-small" x="500" y="212">never seen</text>
<text class="t-mono" x="224" y="250">SHADED = LEARNED PIECE · PLAIN = ONE CHARACTER</text>
</svg>
</div>
<figcaption><b>Fig. 06</b> <span>The real output of Example 2. The underscore marks the end of a word. Common pieces like "low" and "new" become single tokens, and any new word can still be spelled out, falling back to single characters where needed.</span></figcaption>
</figure>

The tokenizer learned that "low" and "new" are common pieces, and that "st" at the end of a word is common too (it ends "lowest", "slowest" and "newest"). It never saw "slowly" or "lowness", but it can still split them, using the pieces it knows and falling back to single letters for the rest. That's why an LLM never meets a word it can't read.

Real tokenizers do the same thing with tens of thousands of merges, learned from a huge sample of text. Most work on bytes rather than letters, so they can handle any language, emoji or symbol. Some useful facts about tokens:

| Fact | What it means for you |
|---|---|
| In English, a token is on average roughly three-quarters of a word | 1,000 tokens is very roughly 750 words |
| Common words are one token; rare words, names and typos are several | A space is usually part of the token: " cat" and "cat" can be different tokens |
| Many other languages need more tokens for the same meaning | Research has found some languages need several times as many tokens as English for the same text, so using an LLM in them can cost more and fit less in the window |
| Numbers are often split into chunks | One reason LLMs can slip up on long arithmetic |
| The model sees token IDs, not letters | Why counting the letters in a word, like the r's in "strawberry", has been surprisingly hard for LLMs |

### Step 2: tokens become vectors

Each token ID is then swapped for a long list of numbers called an **embedding**, or **vector**. Small models use a few hundred numbers per token; large ones use several thousand. The model keeps a big table with one row for every token in its vocabulary, and those rows are learned during training, like every other weight.

What do the numbers mean? No single number has a neat meaning, but together they place each token at a point in a space with thousands of directions. Training pushes tokens that are used in similar ways close together. "Cat" ends up near "dog" and "kitten", far from "street" or "bread".

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 272" role="img" aria-labelledby="g6g-t g6g-d">
<title id="g6g-t">Embeddings place words with similar meanings close together</title>
<desc id="g6g-d">A flat map standing in for a space with thousands of dimensions. Four groups of words, each inside an oval: animals (cat, kitten, dog, puppy) at top left; places (street, road, city) at top right; food (bread, rice, mango) at bottom left; and people (man, woman, king, queen) at bottom right. Two dashed arrows, from man to woman and from king to queen, point in the same direction, showing that a direction in the space can carry a meaning.</desc>
<defs><marker id="g6g-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">A FLAT SKETCH OF A SPACE WITH THOUSANDS OF DIRECTIONS</text>
<ellipse class="s-ring" cx="150" cy="90" rx="110" ry="46"/>
<circle class="s-point" cx="96" cy="78" r="5"/>
<text class="t-small" x="104" y="74">cat</text>
<circle class="s-point" cx="120" cy="104" r="5"/>
<text class="t-small" x="128" y="108">kitten</text>
<circle class="s-point" cx="180" cy="72" r="5"/>
<text class="t-small" x="188" y="76">dog</text>
<circle class="s-point" cx="200" cy="104" r="5"/>
<text class="t-small" x="208" y="108">puppy</text>
<text class="t-mono" x="60" y="150">ANIMALS</text>
<ellipse class="s-ring" cx="490" cy="88" rx="110" ry="44"/>
<circle class="s-mark" cx="430" cy="78" r="5"/>
<text class="t-small" x="438" y="82">street</text>
<circle class="s-mark" cx="480" cy="104" r="5"/>
<text class="t-small" x="488" y="108">road</text>
<circle class="s-mark" cx="540" cy="72" r="5"/>
<text class="t-small" x="548" y="76">city</text>
<text class="t-mono" x="420" y="148">PLACES</text>
<ellipse class="s-ring" cx="140" cy="212" rx="100" ry="40"/>
<circle class="s-mark" cx="90" cy="206" r="5"/>
<text class="t-small" x="98" y="210">bread</text>
<circle class="s-mark" cx="150" cy="226" r="5"/>
<text class="t-small" x="158" y="230">rice</text>
<circle class="s-mark" cx="176" cy="196" r="5"/>
<text class="t-small" x="184" y="200">mango</text>
<text class="t-mono" x="60" y="264">FOOD</text>
<ellipse class="s-ring" cx="460" cy="212" rx="140" ry="44"/>
<circle class="s-dot a-late" cx="360" cy="234" r="5"/>
<text class="t-small" x="368" y="238">man</text>
<circle class="s-dot a-late" cx="414" cy="194" r="5"/>
<text class="t-small" x="422" y="198">woman</text>
<circle class="s-dot a-late" cx="490" cy="234" r="5" style="--at: 0.4s"/>
<text class="t-small" x="498" y="238">king</text>
<circle class="s-dot a-late" cx="544" cy="194" r="5" style="--at: 0.4s"/>
<text class="t-small" x="552" y="198">queen</text>
<path class="s-line s-dash" d="M364 229L408 199" marker-end="url(#g6g-h)"/>
<path class="s-line s-dash" d="M494 229L538 199" marker-end="url(#g6g-h)"/>
<text class="t-mono" x="330" y="268">PEOPLE · SAME ARROW, SAME CHANGE</text>
</svg>
</div>
<figcaption><b>Fig. 07</b> <span>An illustration, not real data. Words used in similar ways end up near each other, and some directions carry meaning: the step from "man" to "woman" is close to the step from "king" to "queen", a pattern word2vec made famous in 2013.</span></figcaption>
</figure>

The model also needs to know the **order** of the tokens. "Dog bites man" and "man bites dog" contain the same tokens. So information about each token's position is mixed in too. Many of today's models do this with a method that slightly rotates each vector according to its position.

At this point every token has a vector, but each vector knows only about its own token. The word "bank" gets the same starting vector in "river bank" and "bank account". Fixing that is the job of the next step. Day 7 goes much deeper into embeddings, because they are also the key to searching documents by meaning.

### Step 3: attention lets words look at each other

This is the heart of the Transformer. Take the sentence:

> The animal didn't cross the street because it was tired.

What does "it" refer to? You know at once: the animal, because streets don't get tired. Change one word, "because it was **wide**", and now "it" is the street. To understand language, a model has to connect words, sometimes across long distances, and the right connection depends on meaning.

**Attention** is the mechanism that makes those connections. For every token, the model computes three vectors from its embedding:

| Vector | The question it answers | Analogy |
|---|---|---|
| **Query** | "What am I looking for?" | A search you type into a library catalogue |
| **Key** | "What do I offer?" | The label on each book's spine |
| **Value** | "What information do I pass on if chosen?" | The contents of the book |

Each token compares its query with the key of every earlier token. A good match gives a high score. The scores are turned into weights that add up to 1, using the same **softmax** as [Day 4](/blog/day-4-deep-learning/#activation-functions-the-part-that-makes-depth-work), and the token collects a weighted mix of the values. The result is a new vector for the token that now carries information from the words it paid attention to.

Here is that calculation with NumPy, using tiny hand-made vectors so you can see what's going on. We ask where the last word looks, "tired" or "wide", when it tries to work out what was tired or wide:

```python
import numpy as np

words = ["the", "animal", "didn't", "cross", "the", "street", "because", "it", "was"]

# Each word's "key": what it offers. 4 made-up features:
#             living thing, place, small grammar word, pronoun
keys = np.array([
    [0, 0, 1, 0],    # the
    [1, 0, 0, 0],    # animal
    [0, 0, 1, 0],    # didn't
    [0, 0, 0, 0],    # cross
    [0, 0, 1, 0],    # the
    [0, 1, 0, 0],    # street
    [0, 0, 1, 0],    # because
    [0.5, 0.5, 0, 1],  # it: could point to either
    [0, 0, 1, 0],    # was
])

# The "query" of the newest word: what it is looking for in the words before it
queries = {
    "tired": np.array([4, 0, 0, 1]),   # only living things get tired
    "wide":  np.array([0, 4, 0, 1]),   # places, not animals, are wide
}

def attention_weights(query, keys):
    scores = keys @ query / np.sqrt(len(query))   # how well each key matches the query
    e = np.exp(scores - scores.max())
    return e / e.sum()                           # softmax: weights that add up to 1

for last_word, q in queries.items():
    w = attention_weights(q, keys)
    print(f'"...because it was {last_word}"')
    print("   " + "  ".join(f"{word} {weight:.0%}" for word, weight in zip(words, w)))
```

```text
"...because it was tired"
   the 5%  animal 39%  didn't 5%  cross 5%  the 5%  street 5%  because 5%  it 24%  was 5%
"...because it was wide"
   the 5%  animal 5%  didn't 5%  cross 5%  the 5%  street 39%  because 5%  it 24%  was 5%
```

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 286" role="img" aria-labelledby="g6h-t g6h-d">
<title id="g6h-t">Where the last word looks, from Example 3</title>
<desc id="g6h-d">Two bar charts of attention weights over the words "the animal didn't cross the street because it was". Top, for the last word "tired": animal gets 39 percent, it gets 24 percent, and every other word 5 percent. Bottom, for the last word "wide": street gets 39 percent, it gets 24 percent, and every other word 5 percent. Changing one word moves the attention from the animal to the street.</desc>
<text class="t-mono" x="24" y="26">"…BECAUSE IT WAS TIRED": WHERE DOES "TIRED" LOOK?</text>
<rect class="s-fill" x="40" y="105" width="28" height="7"/>
<rect class="s-fill--key" x="102" y="54" width="28" height="58"/>
<rect class="s-fill" x="164" y="105" width="28" height="7"/>
<rect class="s-fill" x="226" y="105" width="28" height="7"/>
<rect class="s-fill" x="288" y="105" width="28" height="7"/>
<rect class="s-fill" x="350" y="105" width="28" height="7"/>
<rect class="s-fill" x="412" y="105" width="28" height="7"/>
<rect class="s-fill" x="474" y="76" width="28" height="36"/>
<rect class="s-fill" x="536" y="105" width="28" height="7"/>
<text class="t-small t-mid" x="116" y="48">39%</text>
<text class="t-small t-mid" x="488" y="70">24%</text>
<text class="t-small t-mid" x="54" y="99">5%</text>
<path class="s-line" d="M24 112H616"/>
<text class="t-small t-mid" x="54" y="128">the</text>
<text class="t-strong t-mid" x="116" y="128">animal</text>
<text class="t-small t-mid" x="178" y="128">didn't</text>
<text class="t-small t-mid" x="240" y="128">cross</text>
<text class="t-small t-mid" x="302" y="128">the</text>
<text class="t-small t-mid" x="364" y="128">street</text>
<text class="t-small t-mid" x="426" y="128">because</text>
<text class="t-small t-mid" x="488" y="128">it</text>
<text class="t-small t-mid" x="550" y="128">was</text>
<rect class="s-key a-glow" x="578" y="114" width="44" height="22"/>
<text class="t-strong t-mid" x="600" y="130">tired</text>
<path class="s-flow" pathLength="100" d="M600 114C600 60 300 20 116 46"/>
<text class="t-mono" x="24" y="166">"…BECAUSE IT WAS WIDE": WHERE DOES "WIDE" LOOK?</text>
<rect class="s-fill" x="40" y="245" width="28" height="7"/>
<rect class="s-fill" x="102" y="245" width="28" height="7"/>
<rect class="s-fill" x="164" y="245" width="28" height="7"/>
<rect class="s-fill" x="226" y="245" width="28" height="7"/>
<rect class="s-fill" x="288" y="245" width="28" height="7"/>
<rect class="s-fill--key" x="350" y="194" width="28" height="58"/>
<rect class="s-fill" x="412" y="245" width="28" height="7"/>
<rect class="s-fill" x="474" y="216" width="28" height="36"/>
<rect class="s-fill" x="536" y="245" width="28" height="7"/>
<text class="t-small t-mid" x="364" y="188">39%</text>
<text class="t-small t-mid" x="488" y="210">24%</text>
<text class="t-small t-mid" x="54" y="239">5%</text>
<path class="s-line" d="M24 252H616"/>
<text class="t-small t-mid" x="54" y="268">the</text>
<text class="t-small t-mid" x="116" y="268">animal</text>
<text class="t-small t-mid" x="178" y="268">didn't</text>
<text class="t-small t-mid" x="240" y="268">cross</text>
<text class="t-small t-mid" x="302" y="268">the</text>
<text class="t-strong t-mid" x="364" y="268">street</text>
<text class="t-small t-mid" x="426" y="268">because</text>
<text class="t-small t-mid" x="488" y="268">it</text>
<text class="t-small t-mid" x="550" y="268">was</text>
<rect class="s-key a-glow" x="578" y="254" width="44" height="22" style="--at: 4s"/>
<text class="t-strong t-mid" x="600" y="270">wide</text>
<path class="s-flow" pathLength="100" d="M600 254C600 214 480 170 364 186" style="--at: 4s"/>
</svg>
</div>
<figcaption><b>Fig. 08</b> <span>The real weights from Example 3. Every word starts with 5%, but the one whose key matches the query wins most of the attention. Change "tired" to "wide" and the attention moves from "animal" to "street".</span></figcaption>
</figure>

With "tired", the last word puts 39% of its attention on "animal". With "wide", the same 39% goes to "street". In both cases "it" also gets a good share, because a pronoun is a likely thing to be tired or wide too, and in a real model the vector for "it" would already have been updated, by earlier layers, to point to the right noun.

In a real model, nobody writes these vectors by hand. The model learns three weight tables that turn each embedding into its query, key and value, and training adjusts them, like all its other weights, until the attention patterns help it predict the next token. Nobody tells it that pronouns should look for nouns. It finds that out because it helps.

Three more details make it work at scale:

* **Many heads.** Each layer runs several attention calculations side by side, called **heads**, each with its own queries and keys. Researchers have found heads that track grammar, heads that link a pronoun to its noun, and heads that copy a repeated phrase, though many heads do things that are hard to name.
* **Only looking back.** When generating, a token may only attend to tokens before it, never after. The future hasn't been written yet. (That's why, in Example 3, the *last* word did the looking.)
* **Everything at once.** Attention compares every pair of tokens in one big matrix calculation. That suits modern chips, which do millions of multiplications in parallel, and it's a major reason the Transformer beat the older recurrent networks, which had to read one word at a time.

### Step 4: layer after layer

Attention is only half of each Transformer layer. The other half is a **feed-forward network**: an ordinary neural network, like those in [Day 4](/blog/day-4-deep-learning/#the-main-kinds-of-deep-networks), applied to each token's vector separately. If attention is the tokens talking to each other, the feed-forward part is each token thinking about what it just heard. Research suggests that much of what a model "knows", such as which city is the capital of which country, is stored in these feed-forward weights.

A model stacks dozens of these layers, sometimes more than a hundred. Each layer takes the vectors from the one below, refines them and passes them on, much as [Day 4's layers](/blog/day-4-deep-learning/#why-deep) built up from edges to shapes to objects.

| Layers | What research suggests they tend to handle (roughly, and it varies) |
|---|---|
| Early | Spelling, word pieces, local grammar: which tokens belong together as a word or phrase |
| Middle | Meaning in context: which "bank" this is, what "it" refers to, facts about the things mentioned |
| Late | Planning the output: what kind of token should come next, and which one |

By the top layer, the vector for the last token holds a rich summary of everything before it. A final step turns that vector into a score for every token in the vocabulary, and a softmax turns the scores into probabilities, like Fig. 01.

Does it plan ahead, or only ever think one word at a time? Research suggests some planning happens. In 2025 Anthropic published interpretability research showing that, when one of its models wrote a rhyming poem, it seemed to choose the rhyming word for the end of a line before writing the words leading up to it. Researchers are still working out how far such planning goes.

### Step 5: picking the next token, and repeating

You've seen this step already in [Day 5's temperature example](/blog/day-5-generative-ai/#how-ai-generates-text): the model gives every token a probability, one is picked, with a little randomness controlled by the temperature, and it's added to the text. Then the whole process runs again, now with one more token.

This explains a few things you may have noticed while using a chatbot:

| What you notice | Why |
|---|---|
| The answer appears word by word | It really is produced one token at a time, and apps show each token as soon as it's ready. This is called **streaming** |
| There's a short pause before the first word | The model first reads your whole prompt in one big pass. After that, each new token reuses the work already done (a saved store of keys and values called the **KV cache**), so the following tokens come quickly |
| Long answers cost more than long questions | In most paid APIs, output tokens are priced higher than input tokens, because they have to be produced one pass at a time |
| The same question gets a different answer | The pick involves randomness, unless the temperature is set to zero |
| It can't take back a word | Once a token is picked, it's part of the text. A model that starts down a wrong path tends to keep going, which is one reason step-by-step reasoning helps |

### How the model learned all this

Every weight in every table, the embeddings, the queries, keys and values, and the feed-forward networks, starts out random. Training is the same loop as [Day 2](/blog/day-2-understanding-ai/#step-3-learning-means-turning-the-knobs) and Day 4, done on an enormous scale:

1. Take a chunk of real text, say a few thousand tokens.
2. At every position, ask the model for its probabilities for the next token.
3. Compare with the token that actually came next. The **loss** is high when the model gave the real token a low probability.
4. Use backpropagation to work out how each weight should change to make the real tokens a little more likely, and nudge all the weights.
5. Repeat for trillions of tokens.

One chunk of text gives thousands of training examples at once, since every position is a little next-token test. And the model has to find, on its own, whatever helps: grammar for grammatical text, facts for factual text, arithmetic for worked examples, and the habits of good explanations. No one programs any of it in.

### From model to chatbot: what really gets sent

A chat feels like a conversation, but the model only ever continues one long piece of text. The app turns the conversation into that text using a fixed format called a **chat template**, with markers that say who is speaking. The model was trained, in stages 2 and 3, to write the assistant's part and then stop.

The model also has no memory of its own between requests. Each time you send a message, the app sends the *whole* conversation again. When that's too long for the context window, something has to give. Here's a simplified version of what an app does, with a made-up template and a rough word count standing in for a real tokenizer:

```python
import re

system = "You are a friendly tutor. Answer in two sentences or less."
chat = [
    ("user", "Hi! My name is Rina and I am learning Python."),
    ("assistant", "Nice to meet you, Rina! Python is a great first language."),
    ("user", "What is a list?"),
    ("assistant", "A list is an ordered collection of items, written in square brackets."),
    ("user", "And a dictionary?"),
    ("assistant", "A dictionary stores pairs of keys and values, written in curly braces."),
    ("user", "Do you remember my name?"),
]

def count_tokens(s):
    # A rough stand-in for a real tokenizer: words and punctuation marks
    return len(re.findall(r"\w+|[^\w\s]", s))

def build_prompt(system, chat, budget):
    """Turn the chat into the one long text the model reads, dropping the oldest turns if it's too long."""
    kept = list(chat)
    while True:
        lines = [f"<system> {system}"] + [f"<{role}> {text}" for role, text in kept] + ["<assistant>"]
        prompt = "\n".join(lines)
        if count_tokens(prompt) <= budget or len(kept) <= 1:
            return prompt, len(chat) - len(kept)
        kept = kept[2:]   # forget the oldest question and its answer

for budget in [150, 70]:
    prompt, dropped = build_prompt(system, chat, budget)
    print(f"--- context window of {budget} tokens: {count_tokens(prompt)} used, {dropped} old message(s) dropped ---")
    print(prompt)
    print()
```

```text
--- context window of 150 tokens: 109 used, 0 old message(s) dropped ---
<system> You are a friendly tutor. Answer in two sentences or less.
<user> Hi! My name is Rina and I am learning Python.
<assistant> Nice to meet you, Rina! Python is a great first language.
<user> What is a list?
<assistant> A list is an ordered collection of items, written in square brackets.
<user> And a dictionary?
<assistant> A dictionary stores pairs of keys and values, written in curly braces.
<user> Do you remember my name?
<assistant>

--- context window of 70 tokens: 52 used, 4 old message(s) dropped ---
<system> You are a friendly tutor. Answer in two sentences or less.
<user> And a dictionary?
<assistant> A dictionary stores pairs of keys and values, written in curly braces.
<user> Do you remember my name?
<assistant>
```

Both prompts end with `<assistant>` and nothing after it: that's the model's cue to write the reply. With the bigger window, Rina's name is still in the text, so the model can answer "Yes, Rina!". With the smaller one, her introduction was dropped to make room, so the model simply can't know her name. It isn't being forgetful; the information isn't there.

Notice also the **system prompt** at the top, which the app keeps even when old messages go. That's where an app sets the model's role and rules, such as "you are a friendly tutor". Real apps use cleverer tricks than dropping old messages, such as summarising them, but the principle is the same.

Here is the same idea with a real model, streaming the answer token by token as it's generated. **This one needs an Anthropic account and an API key**, and it isn't free, so no output is shown:

```python
# Needs an API key: pip install anthropic, then set the ANTHROPIC_API_KEY environment variable
import anthropic

client = anthropic.Anthropic()   # reads the key from ANTHROPIC_API_KEY

with client.messages.stream(
    model="claude-haiku-5-5",    # model names change often: check the provider's current list
    max_tokens=200,
    system="You are a friendly tutor. Answer in two sentences or less.",
    messages=[
        {"role": "user", "content": "Hi! My name is Rina and I am learning Python."},
        {"role": "assistant", "content": "Nice to meet you, Rina! Python is a great first language."},
        {"role": "user", "content": "Do you remember my name?"},
    ],
) as stream:
    for text in stream.text_stream:   # pieces of the answer arrive as they're generated
        print(text, end="", flush=True)
```

You send the system prompt and the whole list of messages every time, exactly as in Example 4. The library and the provider's servers handle the chat template and the tokenizer for you.

### Reasoning models: thinking before answering

Since each token is produced by one pass through the network, a model gets a fixed amount of computing per token. A hard problem, such as a tricky maths question, may need more thought than one pass can hold. The fix is surprisingly simple: let the model **write out its working**.

In 2022, researchers found that asking a model to "think step by step", or showing it examples of worked solutions, made it much better at maths and logic problems. This is called **chain-of-thought** prompting. Each written step becomes part of the text, so the next token can build on it, like doing long division on paper instead of in your head.

**Reasoning models** are trained to do this by themselves, with the reasoning training described in [Part 11](#how-an-llm-is-built-three-stages). Before the final answer they produce a long stretch of "thinking" tokens: they try an approach, check it, notice mistakes and try again. Some apps show this thinking; others show a summary or hide it.

| | Standard answer | With reasoning |
|---|---|---|
| How it works | Starts answering straight away | Writes out its working first, then answers |
| Best for | Chat, writing, simple questions | Maths, coding, planning, multi-step problems |
| Speed and cost | Faster, cheaper | Slower and costlier: the thinking tokens count too |
| Typical setting | Default | Often a switch or an "effort" level you can choose |

Reasoning helps, but it isn't magic. A model can still reason its way confidently to a wrong answer, and research has found that the written reasoning doesn't always reflect what actually drove the answer.

### So, does an LLM "understand" language?

This is one of the most debated questions in AI, and serious researchers disagree. Here are the main positions:

| View | The argument |
|---|---|
| **"It's statistics, not understanding"** | It learned which tokens tend to follow which. It has never seen, touched or done anything, so its words aren't connected to the world the way yours are. A 2021 paper famously called LLMs "stochastic parrots" |
| **"It understands in a real, if different, way"** | To predict text well it has built internal representations of meaning, and these can be found and even changed. In 2024 Anthropic reported finding millions of such internal "features" in one of its models, for things like cities, bugs in code and famous landmarks. Turning one feature up changed what the model talked about |
| **"It depends what you mean"** | It clearly handles meaning in useful ways, but in a different way from people. Whether to call that "understanding" is partly a question about the word |

What everyone agrees on matters more in practice: an LLM can explain a concept well and still make an error a child wouldn't. Treat it as a very well-read assistant that is sometimes confidently wrong, not as an oracle.

### LLMs and the brain

[Day 4 compared](/blog/day-4-deep-learning/#where-the-comparison-breaks-down) artificial and biological neurons. For language, the comparison is just as tempting and just as limited:

| | An LLM | A person |
|---|---|---|
| Learns from | Trillions of tokens of text | Millions of words heard and read, plus everything seen, touched and done |
| Learning stops | After training; it doesn't learn from your chat | Never |
| Memory | Only the context window during a conversation | Long-term memory of a lifetime |
| Speed | Reads a book in seconds | Hours |
| Knows when it doesn't know | Poorly | Usually, though not always |
| Energy | A data centre of chips | About 20 watts |

### Common mix-ups

| Mix-up | What's actually true |
|---|---|
| "ChatGPT is the model." | ChatGPT is an app. The models behind it (OpenAI's GPT family) change over time, and the app adds tools such as search, memory and file reading. The same is true of Claude and Gemini. |
| "Tokens are words." | Tokens are pieces from a fixed vocabulary: often a whole common word, but sometimes part of a word, a space plus a word, or a single character. |
| "The model reads my message and then decides what to say." | It produces the answer one token at a time; there is no separate, finished plan sitting behind it, though research suggests some planning ahead. |
| "Attention means the model is paying attention like a person." | It's a weighted average: a calculation that decides how much each earlier token contributes to each token's new vector. |
| "A bigger context window means it remembers everything." | It can *see* more at once, but it still uses the middle of long inputs less well, and it forgets everything when the conversation ends. |
| "Transformers are only for text." | The same architecture now handles images, audio and video, which are also split into tokens. |
| "Fine-tuning teaches the model new facts reliably." | Fine-tuning is better at changing behaviour and style. For facts that must be correct and up to date, giving the model the right documents (RAG, Day 7) works better. |

---

## Day 6 in one minute

* A **large language model** is a huge neural network trained to **predict the next token**. Doing that well, across trillions of tokens, forces it to learn grammar, facts and patterns of reasoning.
* "Large" means billions of **weights**, trillions of tokens of **training text**, and vast **computing power**. Scaling laws showed that bigger models trained on more data make fewer errors, predictably.
* It becomes an assistant in stages: **pre-training**, then **instruction tuning**, then **feedback tuning** (such as RLHF), and often **reasoning training**.
* The **context window** is everything the model can see at once. It has no memory between requests: the app re-sends the whole conversation every time.
* Inside, text becomes **tokens**, tokens become **vectors** (embeddings), and dozens of **Transformer layers** refine them with **attention**, which lets every token gather meaning from the tokens before it, and **feed-forward networks**.
* At the top, the model scores every possible next token, one is **picked**, and the whole process repeats, one token at a time.
* **Reasoning models** write out their working before answering, which helps with maths, code and planning.
* LLMs are powerful but fallible: they **hallucinate**, have a **knowledge cut-off**, and struggle with exact counting. Whether they truly "understand" is still debated.

## Test yourself

Click a question to see the answer.

<details>
<summary>1. In one sentence, what is a large language model trained to do?</summary>
<p>To predict the next token of text, given the tokens before it, across trillions of tokens of training text. Its other abilities grow out of doing that one job extremely well.</p>
</details>
<details>
<summary>2. In Example 1, the model that looked back 6 characters wrote better English but scored lower on unseen text than the 3-character model. Why?</summary>
<p>With only one paragraph to learn from, it memorised long patterns that didn't carry over to new text: it overfitted. Using a long context well needs a lot of training data and a big enough model, which is exactly why LLMs are so large.</p>
</details>
<details>
<summary>3. What's the difference between a base model and a chat model?</summary>
<p>A base model has only been pre-trained to predict the next token, so it continues whatever text you give it, even with more questions. A chat model has also been instruction-tuned and feedback-tuned, so it answers questions and follows instructions helpfully.</p>
</details>
<details>
<summary>4. Why does a tokenizer split text into pieces of words instead of whole words or single letters?</summary>
<p>Whole words would need an impossibly large vocabulary, with no way to handle new words, names or typos. Single letters would make every text very long and harder to process. Word pieces are the compromise: common words get one token, and anything else can be built from a few pieces, as "slowly" was in Example 2.</p>
</details>
<details>
<summary>5. In "The animal didn't cross the street because it was tired", how does attention help the model work out what was tired?</summary>
<p>The query vector for "tired" is compared with the key vectors of all earlier tokens. "Animal" has the key that matches best, so it gets the most weight (39% in Example 3), and its information flows into the new vector. Change "tired" to "wide" and "street" matches best instead.</p>
</details>
<details>
<summary>6. You tell a chatbot your name at the start of a very long conversation, and much later it can't remember it. What probably happened?</summary>
<p>The model has no memory of its own: the app re-sends the conversation each time. Once the conversation grew past the context window, the oldest messages, including your name, were dropped or summarised away, as in Example 4. The information simply wasn't in the text the model saw.</p>
</details>
<details>
<summary>7. Why do reasoning models do better on maths problems, and what does it cost?</summary>
<p>They write out their working before answering, so each step becomes text the next token can build on, giving the model more computation for a hard problem. The cost is time and money: the thinking tokens have to be generated and paid for too. And the reasoning can still lead to a wrong answer.</p>
</details>

---

**Next: [Day 7: AI Technologies](/blog/day-7-ai-technologies/).** Tokens, embeddings and vector databases in more depth, and how RAG lets an LLM answer from your own documents.
