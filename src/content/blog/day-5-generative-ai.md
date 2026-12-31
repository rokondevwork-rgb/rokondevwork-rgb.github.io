---
title: "Day 5: Generative AI — How AI Creates Text, Images and Code, and How It Differs from Traditional AI"
description: "What generative AI is and how it works: how a model learns the patterns in millions of examples and then makes something new, one word, one denoising step or one line of code at a time, with a text generator, a temperature dial and a digit generator built in Python. Then how generative AI differs from the traditional AI that sorts, scores and predicts, where each one fits, and how they work together."
pubDate: 2026-12-29T09:00:00+06:00
category: ai-series
tags: ["AI", "Generative AI", "Machine Learning", "Beginners", "Python"]
draft: false
---

This is **Day 5** of the series. [Day 1](/blog/day-1-introduction-to-ai/) introduced AI and its history, [Day 2](/blog/day-2-understanding-ai/) showed how a model learns by turning its knobs, [Day 3](/blog/day-3-machine-learning/) covered machine learning, and [Day 4](/blog/day-4-deep-learning/) explained deep learning and neural networks. Today is about **generative AI**, the kind of AI that writes, draws and codes:

1. [**What is generative AI?**](#09--what-is-generative-ai-how-ai-generates-text-images-and-code) What it means for a machine to "create", and how it produces text, images and code.
2. [**Generative AI vs traditional AI**](#10--generative-ai-vs-traditional-ai-whats-the-difference) The AI that makes new things versus the AI that sorts, scores and predicts, and why most real products use both.

There are five short Python examples. Each one runs as it is, and every output shown is real. Two use only Python itself, and three need NumPy and scikit-learn (`pip install numpy scikit-learn`). A sixth snippet shows how to call a real chatbot model from Python. That one needs an account and an API key, so no output is shown for it. You can skip all the code and still follow the whole day.

---

## 09 · What is Generative AI? How AI Generates Text, Images, and Code

**Generative AI** is AI that creates new content, such as text, images, sound, video or computer code, after learning the patterns in a very large number of examples.

You have already met it in [Day 1's Fig. 02](/blog/day-1-introduction-to-ai/#ai-machine-learning-deep-learning-and-generative-ai): generative AI sits in the middle of the circles, inside deep learning, which is inside machine learning, which is inside AI. So everything from the last four days still applies. A generative model is a neural network. It learns from examples, it has weights that training adjusts, and it can be wrong.

What's new is the *kind of answer* it gives. The models from Days 3 and 4 answered questions like "is this email spam?" or "which digit is this?". They picked from a short list of answers. A generative model answers requests like "write me a polite reply" or "draw a lighthouse at sunset", where there are millions of acceptable answers and none of them existed before you asked.

### The core idea: learn the patterns, then make something new

Think of someone who has read ten thousand recipes. Ask them for a new soup and they can write one on the spot. They aren't copying any single recipe. They know that soups usually start with onions, that the salt goes in near the end, and that the instructions come after the list of ingredients. They have absorbed the *patterns* of recipes, and they can produce a new one that follows those patterns.

Generative AI works the same way, in two stages:

1. **Learn.** The model studies a huge collection of examples, such as books and web pages, photos with captions, or public code, and adjusts its weights until it captures how those examples tend to look.
2. **Generate.** You give it a **prompt**, an instruction or a starting point. The model then produces something new that fits the patterns it learned and matches your prompt.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 250" role="img" aria-labelledby="g5a-t g5a-d">
<title id="g5a-t">How generative AI works: learn from examples, then generate</title>
<desc id="g5a-d">On the left, three kinds of training data: books and web pages, photos with captions, and public code. Arrows lead into the model in the middle, which learns patterns such as which words follow which, what cats look like and how loops are written. Below the model, your prompt goes in. On the right, three kinds of new content come out: new text, a new image and new code.</desc>
<defs><marker id="g5a-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">1 · TRAINING DATA</text>
<text class="t-mono" x="210" y="28">THE MODEL</text>
<text class="t-mono" x="436" y="28">2 · NEW CONTENT</text>
<rect class="s-box" x="24" y="44" width="150" height="40"/>
<text class="t-small" x="36" y="69">Books and web pages</text>
<rect class="s-box" x="24" y="96" width="150" height="40"/>
<text class="t-small" x="36" y="121">Photos with captions</text>
<rect class="s-box" x="24" y="148" width="150" height="40"/>
<text class="t-small" x="36" y="173">Public code</text>
<path class="s-line" d="M174 64L206 96" marker-end="url(#g5a-h)"/>
<path class="s-line" d="M174 116H206" marker-end="url(#g5a-h)"/>
<path class="s-line" d="M174 168L206 136" marker-end="url(#g5a-h)"/>
<rect class="s-key a-glow" x="210" y="56" width="180" height="110"/>
<text class="t-strong" x="224" y="80">Learns the patterns</text>
<text class="t-small" x="224" y="102">which words follow which</text>
<text class="t-small" x="224" y="122">what a cat looks like</text>
<text class="t-small" x="224" y="142">how a loop is written</text>
<rect class="s-box a-glow" x="210" y="188" width="180" height="46" style="--at: 2s"/>
<text class="t-strong" x="224" y="207">Your prompt</text>
<text class="t-small" x="224" y="225">"a cat asleep in rain"</text>
<path class="s-line" d="M300 188V170" marker-end="url(#g5a-h)"/>
<path class="s-line" d="M390 96L432 66" marker-end="url(#g5a-h)"/>
<path class="s-line" d="M390 111H432" marker-end="url(#g5a-h)"/>
<path class="s-line" d="M390 126L432 156" marker-end="url(#g5a-h)"/>
<rect class="s-out a-glow" x="436" y="44" width="180" height="44" style="--at: 3s"/>
<text class="t-strong" x="450" y="63">New text</text>
<text class="t-small" x="450" y="80">a poem, a summary</text>
<rect class="s-out a-glow" x="436" y="96" width="180" height="44" style="--at: 3.4s"/>
<text class="t-strong" x="450" y="115">New image</text>
<text class="t-small" x="450" y="132">a picture no one drew</text>
<rect class="s-out a-glow" x="436" y="148" width="180" height="44" style="--at: 3.8s"/>
<text class="t-strong" x="450" y="167">New code</text>
<text class="t-small" x="450" y="184">a function, a fix, a test</text>
<path class="s-flow" pathLength="100" d="M174 64L210 100H390L436 66"/>
<path class="s-flow" pathLength="100" d="M300 234V111H390L436 170" style="--at: 2s"/>
<text class="t-mono" x="436" y="226">NOT COPIED: NEWLY MADE</text>
</svg>
</div>
<figcaption><b>Fig. 01</b> <span>Generative AI learns once, from a huge amount of data, and then generates on demand. The prompt steers what comes out, but the patterns all come from training.</span></figcaption>
</figure>

The key word is **patterns**. A generative model doesn't store its training data like a library and hand you a book from the shelf. It stores what it learned in its weights, and it builds each answer fresh. (It can sometimes repeat things it saw many times, word for word. That's one of the problems in the [table further down](#what-generative-ai-gets-wrong).)

### The smallest possible text generator

You can build a tiny generative model with nothing but Python. This one reads a few short sentences, learns which word tends to follow which, and then writes new sentences by picking each next word from the ones it has seen:

```python
import random
from collections import defaultdict

text = """the cat sat on the mat . the dog sat on the rug .
the cat chased the dog . the dog chased the ball .
the cat slept on the rug . the dog slept on the mat .
a bird sat on the fence . the cat watched the bird ."""

# 1. Learn: for every word, count which words came straight after it
next_words = defaultdict(list)
words = text.split()
for current, following in zip(words, words[1:]):
    next_words[current].append(following)

print("After 'the', the model has seen:", sorted(set(next_words["the"])))
print("After 'sat', the model has seen:", sorted(set(next_words["sat"])))

# 2. Generate: start with a word, then keep picking a likely next word
random.seed(52)
for _ in range(4):
    word, sentence = "the", ["the"]
    while word != "." and len(sentence) < 12:
        word = random.choice(next_words[word])   # common followers get picked more often
        sentence.append(word)
    print(" ".join(sentence))
```

```text
After 'the', the model has seen: ['ball', 'bird', 'cat', 'dog', 'fence', 'mat', 'rug']
After 'sat', the model has seen: ['on']
the cat sat on the ball .
the dog sat on the fence .
the cat chased the ball .
the cat watched the cat chased the dog .
```

Look at what came out. **"the cat sat on the ball"**, **"the dog sat on the fence"** and **"the cat chased the ball"** are not in the training text. The model made them by stitching together patterns it had seen: "sat" is always followed by "on", and "the" can be followed by "ball" or "fence". That is generation, in miniature: new sentences that follow the old patterns.

The fourth sentence shows the weakness. "the cat watched the cat chased the dog" is made of familiar pairs of words, but as a whole it makes no sense. This model only looks **one word back**. It has no idea what the sentence is about.

This idea is old. In 1948 Claude Shannon, the founder of information theory, generated English-like text in exactly this way, by picking each word based on the word before it. Today's chatbots do the same basic job, **predict the next piece of text**, but instead of looking one word back they consider thousands of words of context at once, through a neural network with billions of weights. The rest of this section explains how that works for text, then for images, then for code.

| | Example 1's generator | A modern chatbot |
|---|---|---|
| Training text | 8 short sentences | A large share of the public web, books, code and more, trillions of words |
| How far back it looks | 1 word | Thousands to hundreds of thousands of words |
| What it remembers | A list of which word followed which | Billions of weights in a deep network |
| Result | Short, sometimes nonsensical sentences | Fluent essays, translations, programs |
| Same basic job? | Yes: pick a likely next word, add it, repeat | Yes |

### A short history of machines that create

| Year | Milestone | Why it mattered |
|---|---|---|
| 1948 | Shannon's word-by-word text | Showed that statistics alone can produce English-looking text |
| 2013 | **Variational autoencoders** (VAEs) | A network learned to squeeze images into a short code and generate new ones from new codes |
| 2014 | **GANs**, generative adversarial networks | Two networks competing produced the first convincingly realistic faces |
| 2017 | The **Transformer** | The architecture behind almost every language model since, from the paper "Attention Is All You Need" |
| 2020 | **GPT-3**, and modern **diffusion models** | Fluent text from a short prompt; a new, more reliable way to generate images |
| 2021 | DALL·E, GitHub Copilot | Pictures from a sentence, and code suggestions inside the programmer's editor |
| 2022 | Stable Diffusion, ChatGPT | An image model anyone could download and run, and a chatbot that reached the general public |
| 2023 to today | Models that read and make text, images, sound and video together | One model can describe a photo, edit it, and talk about it |

[Day 1's history](/blog/day-1-introduction-to-ai/#2018today-the-age-of-generative-ai) has more on the years since 2018. By February 2026, OpenAI said ChatGPT alone had about **900 million weekly users**.

### How AI generates text

[Day 2 explained](/blog/day-2-understanding-ai/#how-chatgpt-style-models-work) how a chatbot writes: it turns your text into **tokens**, runs them through many Transformer layers, and gives every possible next token a probability. Then it picks one, adds it to the text, and repeats. The whole answer is built one token at a time, exactly like Example 1, only far better informed.

The interesting step is the **pick**. If the model always took the single most likely token, it would give the same, rather flat answer every time. If it picked completely at random, it would write nonsense. Real systems sit in between, and the dial that controls this is called **temperature**.

Temperature changes the probabilities before the pick. Low temperature makes the likely tokens even more likely. High temperature flattens the differences, so unusual tokens get more of a chance. Here it is with made-up scores for the next word after "The cat sat on the":

```python
import numpy as np

# Scores a model might give the next word after "The cat sat on the"
words = ["mat", "floor", "sofa", "roof", "moon"]
scores = np.array([3.0, 2.0, 1.5, 0.5, -1.0])

def probabilities(scores, temperature):
    scaled = scores / temperature
    e = np.exp(scaled - scaled.max())   # softmax, as in Day 4
    return e / e.sum()

rng = np.random.default_rng(7)
for t in [0.5, 1.0, 1.5]:
    p = probabilities(scores, t)
    chances = "  ".join(f"{w} {q:.0%}" for w, q in zip(words, p))
    picks = rng.choice(words, size=10, p=p)
    print(f"temperature {t}: {chances}")
    print(f"   10 picks: {' '.join(picks)}")
```

```text
temperature 0.5: mat 84%  floor 11%  sofa 4%  roof 1%  moon 0%
   10 picks: mat floor mat mat mat floor mat mat mat mat
temperature 1.0: mat 59%  floor 22%  sofa 13%  roof 5%  moon 1%
   10 picks: mat mat mat mat mat mat moon floor floor roof
temperature 1.5: mat 47%  floor 24%  sofa 17%  roof 9%  moon 3%
   10 picks: mat mat floor mat mat floor mat roof floor floor
```

The scores never change. Only the temperature does. At 0.5, "mat" gets 84% and wins eight of ten picks. At 1.5 it drops to 47%, and "roof" and "floor" get a real chance. The function that turns scores into probabilities is the **softmax** from [Day 4](/blog/day-4-deep-learning/#activation-functions-the-part-that-makes-depth-work).

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 252" role="img" aria-labelledby="g5b-t g5b-d">
<title id="g5b-t">The same scores at three temperatures</title>
<desc id="g5b-d">Three bar charts of the chances for the next word after "The cat sat on the", from Example 2. At temperature 0.5: mat 84 percent, floor 11, sofa 4, roof 1, moon 0. At temperature 1.0: mat 59, floor 22, sofa 13, roof 5, moon 1. At temperature 1.5: mat 47, floor 24, sofa 17, roof 9, moon 3. Below each chart are the counts from ten real picks: at 0.5, mat 8 and floor 2; at 1.0, mat 6, floor 2, roof 1 and moon 1; at 1.5, mat 5, floor 4 and roof 1.</desc>
<text class="t-mono" x="24" y="28">TEMPERATURE 0.5</text>
<text class="t-small" x="24" y="61">mat</text>
<rect class="s-fill--key a-grow" x="68" y="48" width="101" height="16"/>
<text class="t-small" x="175" y="61">84%</text>
<text class="t-small" x="24" y="89">floor</text>
<rect class="s-fill a-grow" x="68" y="76" width="13" height="16" style="--at: 0.2s"/>
<text class="t-small" x="87" y="89">11%</text>
<text class="t-small" x="24" y="117">sofa</text>
<rect class="s-fill a-grow" x="68" y="104" width="5" height="16" style="--at: 0.4s"/>
<text class="t-small" x="79" y="117">4%</text>
<text class="t-small" x="24" y="145">roof</text>
<rect class="s-fill a-grow" x="68" y="132" width="1.5" height="16" style="--at: 0.6s"/>
<text class="t-small" x="75" y="145">1%</text>
<text class="t-small" x="24" y="173">moon</text>
<text class="t-small" x="72" y="173">0%</text>
<text class="t-mono" x="232" y="28">TEMPERATURE 1.0</text>
<text class="t-small" x="232" y="61">mat</text>
<rect class="s-fill--key a-grow" x="276" y="48" width="71" height="16" style="--at: 0.8s"/>
<text class="t-small" x="353" y="61">59%</text>
<text class="t-small" x="232" y="89">floor</text>
<rect class="s-fill a-grow" x="276" y="76" width="26" height="16" style="--at: 1s"/>
<text class="t-small" x="308" y="89">22%</text>
<text class="t-small" x="232" y="117">sofa</text>
<rect class="s-fill a-grow" x="276" y="104" width="16" height="16" style="--at: 1.2s"/>
<text class="t-small" x="298" y="117">13%</text>
<text class="t-small" x="232" y="145">roof</text>
<rect class="s-fill a-grow" x="276" y="132" width="6" height="16" style="--at: 1.4s"/>
<text class="t-small" x="288" y="145">5%</text>
<text class="t-small" x="232" y="173">moon</text>
<rect class="s-fill a-grow" x="276" y="160" width="1.5" height="16" style="--at: 1.6s"/>
<text class="t-small" x="283" y="173">1%</text>
<text class="t-mono" x="440" y="28">TEMPERATURE 1.5</text>
<text class="t-small" x="440" y="61">mat</text>
<rect class="s-fill--key a-grow" x="484" y="48" width="56" height="16" style="--at: 1.8s"/>
<text class="t-small" x="546" y="61">47%</text>
<text class="t-small" x="440" y="89">floor</text>
<rect class="s-fill a-grow" x="484" y="76" width="29" height="16" style="--at: 2s"/>
<text class="t-small" x="519" y="89">24%</text>
<text class="t-small" x="440" y="117">sofa</text>
<rect class="s-fill a-grow" x="484" y="104" width="20" height="16" style="--at: 2.2s"/>
<text class="t-small" x="510" y="117">17%</text>
<text class="t-small" x="440" y="145">roof</text>
<rect class="s-fill a-grow" x="484" y="132" width="11" height="16" style="--at: 2.4s"/>
<text class="t-small" x="501" y="145">9%</text>
<text class="t-small" x="440" y="173">moon</text>
<rect class="s-fill a-grow" x="484" y="160" width="4" height="16" style="--at: 2.6s"/>
<text class="t-small" x="494" y="173">3%</text>
<path class="s-faint" d="M24 188H616"/>
<text class="t-mono" x="24" y="206">10 REAL PICKS</text>
<text class="t-small" x="24" y="224">mat ×8, floor ×2</text>
<text class="t-mono" x="232" y="206">10 REAL PICKS</text>
<text class="t-small" x="232" y="224">mat ×6, floor ×2, roof, moon</text>
<text class="t-mono" x="440" y="206">10 REAL PICKS</text>
<text class="t-small" x="440" y="224">mat ×5, floor ×4, roof</text>
<text class="t-mono" x="24" y="246">LOW = SAFE AND PREDICTABLE · HIGH = VARIED, AND MORE LIKELY TO GO WRONG</text>
</svg>
</div>
<figcaption><b>Fig. 02</b> <span>The real numbers from Example 2. Turning the temperature up doesn't change what the model knows, only how adventurous its picks are. Even at 1.0, "moon" won once in ten tries.</span></figcaption>
</figure>

This is also why the same question can get a different answer each time you ask, and why a chatbot can be **confidently wrong**. As Day 2 put it, the model is built to produce *likely-sounding* text. When the likely-sounding answer and the true answer differ, the model has no built-in way to notice. Such made-up answers are called **hallucinations**.

| Setting | What it does | Good for |
|---|---|---|
| **Low temperature** (around 0 to 0.3) | Nearly always takes the top token | Facts, code, data extraction: anything with a right answer |
| **Medium** (around 0.7 to 1) | Mostly likely tokens, some variety | Everyday writing and chat |
| **High** (above 1) | Unusual tokens get a real chance | Brainstorming, poetry, many different ideas |

### Pre-training, then teaching it to help

A model that has only learned to predict the next token is not yet a helpful assistant. Ask it "What is the capital of France?" and it might continue with "What is the capital of Germany?", because lists of quiz questions are common on the web. [Day 3 described](/blog/day-3-machine-learning/#how-chatgpt-style-models-combine-them) the three stages that turn it into a chatbot:

| Stage | What the model learns | Analogy |
|---|---|---|
| **Pre-training** | To predict the next token across a huge amount of text. This is where its knowledge and fluency come from | Reading a whole library |
| **Fine-tuning** | To follow instructions, from many examples of good questions and answers | An apprenticeship with a patient teacher |
| **Feedback** | Which answers people prefer: helpful, honest, safe | Getting marked by customers, and improving |

Tomorrow's post, Day 6, is entirely about these large language models.

### How AI generates images

An image is a grid of numbers, one or three per pixel, as [Day 2 showed](/blog/day-2-understanding-ai/#step-1-everything-becomes-numbers). A 1,024 × 1,024 colour picture is about three million numbers, and predicting them one at a time like words would be slow. Most of today's image generators use a different trick called **diffusion**.

Here is the idea. During training, the model is shown millions of real images with their captions. Each image is gradually spoiled by adding random noise, like static on an old TV, until nothing is left but noise. The model's only job is to look at a noisy picture, plus its caption, and **guess which part is noise**, so the noise can be removed. That is a learnable task, a bit like cleaning a smudged photo.

To generate, the model runs the process backwards. It starts with **pure random noise**, guesses the noise, removes a little of it, and repeats, often a few dozen times. Each step makes the picture a little cleaner. Because the caption steers every guess, the picture that emerges matches your prompt.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="g5c-t g5c-d">
<title id="g5c-t">How a diffusion model turns noise into a picture</title>
<desc id="g5c-d">Four small 8 by 8 pixel grids from left to right. The first is pure random noise. In the second, a rough shape starts to show through the noise. In the third, a small house with a roof and a door is clearly visible, with a few stray pixels. The fourth is a clean picture of the house. Underneath, a box says that the prompt "a small house" steers every step.</desc>
<defs><marker id="g5c-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="32">START: NOISE</text>
<text class="t-mono" x="180" y="32">EARLY STEP</text>
<text class="t-mono" x="336" y="32">LATER STEP</text>
<text class="t-mono" x="492" y="32">LAST STEP</text>
<rect class="s-box a-glow" x="24" y="44" width="130" height="128"/>
<rect class="s-box a-glow" x="180" y="44" width="130" height="128" style="--at: 1.6s"/>
<rect class="s-box a-glow" x="336" y="44" width="130" height="128" style="--at: 3.2s"/>
<rect class="s-box a-glow" x="492" y="44" width="130" height="128" style="--at: 4.8s"/>
<rect class="s-cell" x="33" y="52" width="112" height="112"/>
<rect class="s-cell s-cell--mid" x="33" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="47" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="75" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="103" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="117" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="33" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="89" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="75" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="103" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="117" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="75" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="103" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="117" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="131" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="61" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="89" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="103" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="117" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="33" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="47" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="61" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="103" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="47" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="75" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="117" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="131" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="33" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="47" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="89" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="103" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="117" y="150" width="14" height="14"/>
<path class="s-faint" d="M47 52V164M61 52V164M75 52V164M89 52V164M103 52V164M117 52V164M131 52V164M33 66H145M33 80H145M33 94H145M33 108H145M33 122H145M33 136H145M33 150H145"/>
<rect class="s-cell" x="189" y="52" width="112" height="112"/>
<rect class="s-cell s-cell--ink" x="189" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="231" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="245" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="203" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="217" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="231" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="245" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="217" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="245" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="259" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="273" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="189" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="203" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="217" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="273" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="217" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="245" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="273" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="287" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="203" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="203" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="259" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="273" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="203" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="217" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="231" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="245" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="259" y="150" width="14" height="14"/>
<path class="s-faint" d="M203 52V164M217 52V164M231 52V164M245 52V164M259 52V164M273 52V164M287 52V164M189 66H301M189 80H301M189 94H301M189 108H301M189 122H301M189 136H301M189 150H301"/>
<rect class="s-cell" x="345" y="52" width="112" height="112"/>
<rect class="s-cell s-cell--ink" x="387" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--mid" x="359" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="373" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="415" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="373" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="345" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="373" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="415" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="443" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="443" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="359" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="373" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="387" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="401" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="415" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="429" y="150" width="14" height="14"/>
<path class="s-faint" d="M359 52V164M373 52V164M387 52V164M401 52V164M415 52V164M429 52V164M443 52V164M345 66H457M345 80H457M345 94H457M345 108H457M345 122H457M345 136H457M345 150H457"/>
<rect class="s-cell" x="501" y="52" width="112" height="112"/>
<rect class="s-cell s-cell--ink" x="543" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="52" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="529" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="571" y="66" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="529" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="571" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="80" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="501" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="529" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="571" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="599" y="94" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="108" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="122" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="136" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="515" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="529" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="543" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="557" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="571" y="150" width="14" height="14"/>
<rect class="s-cell s-cell--ink" x="585" y="150" width="14" height="14"/>
<path class="s-faint" d="M515 52V164M529 52V164M543 52V164M557 52V164M571 52V164M585 52V164M599 52V164M501 66H613M501 80H613M501 94H613M501 108H613M501 122H613M501 136H613M501 150H613"/>
<path class="s-line" d="M154 108H176" marker-end="url(#g5c-h)"/>
<path class="s-line" d="M310 108H332" marker-end="url(#g5c-h)"/>
<path class="s-line" d="M466 108H488" marker-end="url(#g5c-h)"/>
<text class="t-small" x="24" y="192">random pixels</text>
<text class="t-small" x="180" y="192">a rough shape</text>
<text class="t-small" x="336" y="192">a house, a few specks</text>
<text class="t-small" x="492" y="192">a clean picture</text>
<rect class="s-key" x="24" y="208" width="598" height="36"/>
<text class="t-strong t-mid" x="323" y="231">The prompt "a small house" steers every step</text>
</svg>
</div>
<figcaption><b>Fig. 03</b> <span>A simplified picture of diffusion. At each step the model guesses which part of the image is noise and removes a little of it. Real models work on millions of pixels, or on a compressed version of them, and take a few dozen steps.</span></figcaption>
</figure>

Because generation starts from random noise, a different starting noise gives a different picture for the same prompt. That is why image tools usually offer you four versions at once, and why you can rarely get exactly the same image twice unless you reuse the same random **seed**, just as Example 2 reused `default_rng(7)`.

### A real example: generating new handwritten digits

A full diffusion model is far too big to train here. But the core idea, **learn where real examples lie, then draw new ones from there**, works even with a small, classic model. This example uses the same 1,797 handwritten digits as [Day 4's Example 3](/blog/day-4-deep-learning/#a-real-example-reading-handwritten-digits). Instead of *reading* digits, it *writes* new ones:

```python
import numpy as np
from sklearn.datasets import load_digits
from sklearn.decomposition import PCA
from sklearn.neighbors import KernelDensity

# The same 1,797 handwritten digits as Day 4, 8 x 8 pixels each
digits = load_digits()

# 1. Squeeze each 64-pixel image down to 15 numbers that keep its overall shape
pca = PCA(n_components=15, whiten=False, random_state=0)
codes = pca.fit_transform(digits.data)

# 2. Learn how those 15 numbers are spread out: where digits are common, and where they are rare
kde = KernelDensity(bandwidth=3.0).fit(codes)

# 3. Generate: draw new points from that spread, and turn them back into pixels
new_codes = kde.sample(3, random_state=1)
new_images = pca.inverse_transform(new_codes).clip(0, 16)

shades = " .:#"   # blank, light, medium, dark
for n, img in enumerate(new_images, 1):
    print(f"New digit {n}:")
    for row in img.reshape(8, 8):
        print("   " + "".join(shades[min(int(v / 16 * 4), 3)] * 2 for v in row))

# Is any new image an exact copy of a training image?
closest = np.abs(digits.data[None, :, :] - new_images[:, None, :]).sum(axis=2).min(axis=1)
print("Pixel difference from the closest real digit:", closest.round(0))
```

```text
New digit 1:
       ######..    
     ..######::    
     ......::..    
       ..####      
         ####::    
           ::##    
         ::####..  
       ######..    
New digit 2:
       ####::..    
     ..::..##::    
         ..##::    
         ######..  
       ####::::..  
       ::##..      
       ::::..      
       ##::        
New digit 3:
       ..####..    
       ##::::::    
     ..##    ::    
     ..::    ::..  
     ..::    ::::  
     ..::    ::..  
       ##::::::    
       ..##::      
Pixel difference from the closest real digit: [76. 93. 58.]
```

Squint and you'll see a **3**, something like a **7** with a crossbar, and a **0**. None of them is a copy: each one differs from the most similar real scan. The model learned the *shapes* digits tend to have, and drew new ones in between. Step 1 is the same squeeze-into-a-short-code idea as the **autoencoder** in [Day 4's list of networks](/blog/day-4-deep-learning/#the-main-kinds-of-deep-networks), and step 3 is the "sample, then decode" move that real image generators make, with vastly bigger models.

<figure class="fig" style="--cycle: 6s">
<div class="fig-art">
<svg viewBox="0 0 640 252" role="img" aria-labelledby="g5d-t g5d-d">
<title id="g5d-t">The three digits generated in Example 3</title>
<desc id="g5d-d">Three 8 by 8 pixel grids drawn from the real output of Example 3, with dark and medium pixels shaded. The first reads as a 3, the second looks like a 7 with a crossbar, and the third is a 0. Their pixel differences from the closest real digit are 76, 93 and 58.</desc>
<text class="t-mono" x="48" y="34">NEW DIGIT 1</text>
<text class="t-mono" x="248" y="34">NEW DIGIT 2</text>
<text class="t-mono" x="448" y="34">NEW DIGIT 3</text>
<rect class="s-box a-glow" x="40" y="40" width="160" height="160"/>
<rect class="s-box a-glow" x="240" y="40" width="160" height="160" style="--at: 1s"/>
<rect class="s-box a-glow" x="440" y="40" width="160" height="160" style="--at: 2s"/>
<rect class="s-cell" x="48" y="48" width="144" height="144"/>
<rect class="s-cell s-cell--ink" x="84" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="102" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="84" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="102" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="138" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="120" y="84" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="102" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="102" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="138" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="120" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="138" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="102" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="138" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="84" y="174" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="102" y="174" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="120" y="174" width="18" height="18"/>
<path class="s-faint" d="M66 48V192M84 48V192M102 48V192M120 48V192M138 48V192M156 48V192M174 48V192M48 66H192M48 84H192M48 102H192M48 120H192M48 138H192M48 156H192M48 174H192"/>
<rect class="s-cell" x="248" y="48" width="144" height="144"/>
<rect class="s-cell s-cell--ink" x="284" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="302" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="320" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="284" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="320" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="338" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="320" y="84" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="338" y="84" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="302" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="320" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="338" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="284" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="302" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="320" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="338" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="284" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="302" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="284" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="302" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="284" y="174" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="302" y="174" width="18" height="18"/>
<path class="s-faint" d="M266 48V192M284 48V192M302 48V192M320 48V192M338 48V192M356 48V192M374 48V192M248 66H392M248 84H392M248 102H392M248 120H392M248 138H392M248 156H392M248 174H392"/>
<rect class="s-cell" x="448" y="48" width="144" height="144"/>
<rect class="s-cell s-cell--ink" x="502" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="520" y="48" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="484" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="502" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="520" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="66" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="484" y="84" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="84" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="484" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="102" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="484" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="556" y="120" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="484" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="138" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="484" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="502" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="520" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="538" y="156" width="18" height="18"/>
<rect class="s-cell s-cell--ink" x="502" y="174" width="18" height="18"/>
<rect class="s-cell s-cell--mid" x="520" y="174" width="18" height="18"/>
<path class="s-faint" d="M466 48V192M484 48V192M502 48V192M520 48V192M538 48V192M556 48V192M574 48V192M448 66H592M448 84H592M448 102H592M448 120H592M448 138H592M448 156H592M448 174H592"/>
<text class="t-strong" x="48" y="222">Reads as a 3</text>
<text class="t-strong" x="248" y="222">Probably a 7</text>
<text class="t-strong" x="448" y="222">A 0</text>
<text class="t-small" x="48" y="240">76 from nearest real scan</text>
<text class="t-small" x="248" y="240">93 from nearest real scan</text>
<text class="t-small" x="448" y="240">58 from nearest real scan</text>
</svg>
</div>
<figcaption><b>Fig. 04</b> <span>The real output of Example 3, with the lightest pixels left blank. A model that learned what digits look like can draw new ones that no one wrote. The second one is ambiguous, much like the 7 that puzzled Day 4's network.</span></figcaption>
</figure>

### Three ways to generate an image

Diffusion is today's favourite, but it isn't the only approach:

| Approach | The idea in one line | Strengths | Weaknesses |
|---|---|---|---|
| **GAN** (2014) | A forger network and a detective network compete | Very fast once trained; sharp images | Hard to train; tends to make many similar images |
| **Diffusion** (2020 onwards) | Start from noise and clean it up, step by step | High quality, wide variety, easy to steer with text | Many steps make it slower |
| **Token by token** | Treat image patches like words and predict them one after another | Shares the same machinery as a language model, so text and pictures mix easily | Can be slow for large pictures |

The GAN deserves a picture, because the idea is so clever. One network, the **generator**, makes fake images. A second network, the **discriminator**, is shown a mix of fakes and real photos and has to say which is which. Each one trains against the other. As the detective gets sharper, the forger has to get better, until its fakes are hard to tell apart from the real thing.

<figure class="fig" style="--cycle: 6s">
<div class="fig-art">
<svg viewBox="0 0 640 240" role="img" aria-labelledby="g5e-t g5e-d">
<title id="g5e-t">How a GAN works: a forger and a detective</title>
<desc id="g5e-d">On the left, the generator, the forger, turns random noise into a fake image. In the middle are a fake image and a real photo. On the right, the discriminator, the detective, looks at each image and answers real or fake. A dashed feedback line runs from the detective back to the forger: each time a fake is caught, the forger learns how to make a better one.</desc>
<defs><marker id="g5e-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">TWO NETWORKS, ONE GAME</text>
<rect class="s-key a-glow" x="24" y="62" width="170" height="70"/>
<text class="t-strong" x="38" y="88">Generator</text>
<text class="t-small" x="38" y="106">the forger: turns random</text>
<text class="t-small" x="38" y="122">noise into a fake image</text>
<rect class="s-box" x="236" y="44" width="110" height="40"/>
<text class="t-small t-mid" x="291" y="68">fake image</text>
<rect class="s-box" x="236" y="112" width="110" height="40"/>
<text class="t-small t-mid" x="291" y="136">real photo</text>
<path class="s-line" d="M194 80L232 66" marker-end="url(#g5e-h)"/>
<path class="s-line" d="M346 64L386 86" marker-end="url(#g5e-h)"/>
<path class="s-line" d="M346 132L386 110" marker-end="url(#g5e-h)"/>
<rect class="s-box a-glow" x="390" y="62" width="140" height="70" style="--at: 2s"/>
<text class="t-strong" x="402" y="88">Discriminator</text>
<text class="t-small" x="402" y="106">the detective: which</text>
<text class="t-small" x="402" y="122">one is real?</text>
<path class="s-line" d="M530 97H554" marker-end="url(#g5e-h)"/>
<rect class="s-out" x="558" y="72" width="58" height="50"/>
<text class="t-small t-mid" x="587" y="93">real</text>
<text class="t-small t-mid" x="587" y="111">or fake?</text>
<path class="s-line s-dash" d="M460 132V188H109V136" marker-end="url(#g5e-h)"/>
<text class="t-small t-mid" x="284" y="206">feedback: how the fake was caught, so the next one is better</text>
<path class="s-flow" pathLength="100" d="M194 80L236 64H346L390 86H530"/>
<path class="s-flow s-flow--back" pathLength="100" d="M460 132V188H109V136" style="--at: 2.4s"/>
<text class="t-mono" x="24" y="232">TRAINING ENDS WHEN THE DETECTIVE CAN NO LONGER TELL THEM APART</text>
</svg>
</div>
<figcaption><b>Fig. 05</b> <span>A GAN trains two networks against each other. Once training is over, the detective is thrown away, and the forger alone becomes the image generator.</span></figcaption>
</figure>

### How AI generates code

To a language model, code is just more text. Programming languages are, if anything, easier than English: the grammar is strict, the same patterns repeat millions of times, and huge amounts of code are published openly. A model trained on that code, plus the documentation and the questions and answers around it, learns how a loop is written, what usually follows `def`, and how a typical bug is fixed.

Coding assistants use this in several ways:

| What you do | What the assistant does |
|---|---|
| Type the start of a function | Suggests the rest, line by line, like autocomplete |
| Describe a task in plain words | Writes a first version of the code |
| Paste an error message | Explains it and suggests a fix |
| Ask "what does this do?" | Explains unfamiliar code in plain language |
| Ask for tests | Writes test cases for your function |
| Hand over a whole task (newer tools) | Reads files, edits them, runs the tests and tries again. These are **agents**, the topic of Day 8 |

The danger is the same as with text: the code is **likely-looking**, not guaranteed correct. It can call a function that doesn't exist, miss an edge case, or introduce a security hole, and it looks just as confident either way. So you check it the way you'd check any code: by testing it. Suppose an assistant suggested this:

```python
# Suppose an AI assistant suggested this function. It looks right at first glance.
def is_leap_year(year):
    return year % 4 == 0 and year % 100 != 0

# Before you trust it, test it against cases where you know the answer
known_answers = {2024: True, 2025: False, 2026: False, 1900: False, 2000: True}

for year, expected in known_answers.items():
    got = is_leap_year(year)
    result = "ok" if got == expected else "WRONG"
    print(f"{year}: expected {expected!s:5}  got {got!s:5}  {result}")
```

```text
2024: expected True   got True   ok
2025: expected False  got False  ok
2026: expected False  got False  ok
1900: expected False  got False  ok
2000: expected True   got False  WRONG
```

Four out of five tests pass, and the bug would sit quietly until the next year divisible by 400. The full rule is: divisible by 4, except years divisible by 100, *unless* they are also divisible by 400. The fix is `year % 4 == 0 and (year % 100 != 0 or year % 400 == 0)`. The lesson isn't that AI-written code is bad. It's that code you didn't think through yourself needs tests, whoever wrote it.

### Calling a real model from Python

Real generative models are far too large to run in a short script, so developers usually call them over the internet through an **API**. Here is what that looks like with Anthropic's Python library. **This one needs an Anthropic account and an API key**, and it isn't free, so no output is shown:

```python
# Needs an API key: pip install anthropic, then set the ANTHROPIC_API_KEY environment variable
import anthropic

client = anthropic.Anthropic()   # reads the key from ANTHROPIC_API_KEY
message = client.messages.create(
    model="claude-sonnet-5-6",   # model names change often: check the provider's current list
    max_tokens=300,
    messages=[{"role": "user", "content": "Write a Python function that checks whether a year is a leap year."}],
)
print(message.content[0].text)
```

Other providers, such as OpenAI and Google, offer very similar libraries: you send a list of messages and get text back. Day 9 is about building AI applications in Python, and it will go much further.

### Audio, video and everything else

The same ideas, predicting the next piece or cleaning up noise, now work across almost every kind of content:

| What it makes | How it typically works | Everyday examples |
|---|---|---|
| **Text** | Next-token prediction with a Transformer | Chatbots, writing help, translation, summaries |
| **Images** | Diffusion, guided by a text prompt | Illustrations, product mock-ups, photo editing by instruction |
| **Code** | Next-token prediction, trained heavily on code | Coding assistants inside the editor |
| **Speech** | Sound broken into small audio tokens, then predicted | Read-aloud voices, real-time voice chat, dubbing |
| **Music** | Audio tokens or diffusion on sound | Short songs and backing tracks from a description |
| **Video** | Diffusion over many frames at once, keeping them consistent | Short clips from a sentence or a still image |
| **Molecules and proteins** | Diffusion over 3D shapes | Designing candidate proteins and drugs for scientists to test |

Many recent models are **multimodal**: one model reads and produces several kinds of content. You can show it a photo of your fridge and ask for a recipe, or describe a change and have it edit a picture.

### Prompts: how you steer a generative model

The prompt is your steering wheel. The model only knows what you tell it, plus its training, so a vague request gets a generic answer:

| Weak prompt | Better prompt | Why it's better |
|---|---|---|
| "Write an email." | "Write a short, friendly email to my landlord asking to fix the kitchen tap this week." | Says who it's for, the purpose, the tone and the length |
| "Explain photosynthesis." | "Explain photosynthesis to a 12-year-old in five sentences, with one everyday example." | Sets the audience and the size |
| "Fix my code." | "This function should return the average of a list, but it crashes on an empty list. Here is the code and the error: …" | Gives the goal, the symptom and the evidence |
| "A picture of a house." | "A small white house on a hill at sunrise, watercolour style, wide view." | Names the subject, setting, style and framing |
| "Is this right?" | "Check these figures for arithmetic mistakes and list any you find, with the line number." | Asks for a specific, checkable job |

### What generative AI gets wrong

| Problem | What happens | What helps |
|---|---|---|
| **Hallucinations** | Confident, fluent answers that are false: invented facts, quotes, references or functions | Ask for sources and check them; give the model the documents it should use (that's **RAG**, Day 7); lower temperature for factual work |
| **Out-of-date knowledge** | The model only knows what was in its training data, up to a cut-off date | Tools that let it search the web or read your files |
| **Bias** | It copies the patterns in its data, unfair ones included, as in [Day 3](/blog/day-3-machine-learning/#what-makes-learning-go-wrong) | Careful data, testing across groups, human review |
| **Copying** | It can sometimes reproduce text or images it saw many times in training | Filters that check outputs; care with what you publish |
| **Copyright questions** | Whether training on copyrighted work is allowed is being argued in courts in several countries | Follow your provider's terms and your local law. In the US, the Copyright Office said in January 2025 that material generated entirely by AI can't be copyrighted, though a person's own creative contributions can be |
| **Deepfakes and scams** | Realistic fake voices, photos and videos of real people | Labels and watermarks, verification habits, the laws below |
| **Privacy** | Whatever you type may be stored, depending on the service | Don't paste passwords, personal details or company secrets into tools you don't control |
| **Cost and energy** | Large models need data centres full of specialised chips | Smaller models for simple jobs; only use generation where it helps |

### Labels for AI-made content

Because AI-made images, voices and text can look real, rules about labelling are arriving. The best-known is the EU's **AI Act**, whose transparency rules (Article 50) have applied since **2 August 2026**:

| Who | What they must do |
|---|---|
| Companies offering generative AI | Mark AI-generated audio, images, video and text in a machine-readable way, so it can be detected as AI-made. Systems already on the market before 2 August 2026 had until **2 December 2026** |
| Anyone publishing a deepfake | Tell people clearly that it was made or changed by AI. Obviously artistic, satirical or fictional work only needs a light disclosure |
| Anyone publishing AI-written text to inform the public on matters of public interest | Say it was AI-generated, unless a person reviewed it and someone takes editorial responsibility |
| Chatbots | Make clear you're talking to an AI, unless it's obvious |

The European Commission also published a voluntary **Code of Practice** on marking and labelling AI-generated content in June 2026. Outside the law, many companies add invisible **watermarks** to what their models make, and the **C2PA** "Content Credentials" standard attaches a record of how a picture or video was made. None of these is perfect: watermarks can sometimes be removed, and a missing label doesn't prove something is real.

### Myths and facts

| Myth | Fact |
|---|---|
| "Generative AI looks things up, like a search engine." | It generates from patterns stored in its weights. Unless it's connected to a search tool, it isn't looking anything up, which is why it can invent facts. |
| "It just copies and pastes from its training data." | Mostly it builds new combinations, like Example 1's "the dog sat on the fence". But it *can* repeat things it saw many times. |
| "It understands what it writes the way you do." | It is extremely good at likely text. Whether that counts as understanding is debated, but it has no built-in way to check its claims against the world. |
| "The same prompt always gives the same answer." | Not usually: picking involves chance (Example 2), and image models start from random noise. |
| "Bigger temperature means a smarter, more creative model." | Temperature changes only how adventurous the picks are, not what the model knows. Too high and it writes nonsense. |
| "AI-generated code is either perfect or useless." | It is often a good first draft with mistakes in the edges, like Example 4. Test it. |
| "Generative AI is a new invention." | The ideas go back to 1948; what's new since about 2020 is the scale of data, computing and model size. |

---

## 10 · Generative AI vs Traditional AI: What's the Difference?

When people say **traditional AI**, they usually mean the AI that came before the generative boom and still runs most of the world's automated decisions. It comes in two kinds:

* **Rule-based systems.** People write the rules, as in the [expert systems of the 1980s](/blog/day-1-introduction-to-ai/#19801987-the-expert-systems-boom). Example: "if the payment comes from a new country and is over $1,000, flag it."
* **Predictive machine learning.** The models of [Day 3](/blog/day-3-machine-learning/#supervised-learning-learning-with-an-answer-key) and [Day 4](/blog/day-4-deep-learning/): they learn from labelled examples to **classify** (spam or not?), **predict** (what will sales be next week?), **rank** (which film will you like?) or **detect** (is this payment unusual?).

"Traditional" doesn't mean old-fashioned or obsolete. Your bank's fraud checks, your email's spam filter, your phone's face unlock and the route your maps app picks all run on it, every second of the day.

### The one-sentence difference

**Traditional AI analyses and decides. Generative AI creates.**

Give both the same customer email. Traditional AI tells you *what it is*: a complaint, urgent, about delivery. Generative AI writes *something new*: a reply.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 236" role="img" aria-labelledby="g5g-t g5g-d">
<title id="g5g-t">The same email, given to traditional AI and to generative AI</title>
<desc id="g5g-d">On the left, a customer email saying their order arrived broken. An upper arrow leads to traditional AI, which outputs a label: complaint, urgent, about delivery. A lower arrow leads to generative AI, which outputs a newly written reply that begins "Sorry to hear that". Traditional AI picks from fixed answers; generative AI writes a new one.</desc>
<defs><marker id="g5g-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">INPUT</text>
<text class="t-mono" x="244" y="28">MODEL</text>
<text class="t-mono" x="440" y="28">OUTPUT</text>
<rect class="s-box" x="24" y="82" width="170" height="66"/>
<text class="t-strong" x="36" y="106">A customer email</text>
<text class="t-small" x="36" y="126">"My order arrived</text>
<text class="t-small" x="36" y="141">broken…"</text>
<path class="s-line" d="M194 100L240 66" marker-end="url(#g5g-h)"/>
<path class="s-line" d="M194 130L240 164" marker-end="url(#g5g-h)"/>
<rect class="s-box a-glow" x="244" y="40" width="150" height="56"/>
<text class="t-strong" x="256" y="64">Traditional AI</text>
<text class="t-small" x="256" y="82">classifies it</text>
<rect class="s-key a-glow" x="244" y="136" width="150" height="56" style="--at: 3s"/>
<text class="t-strong" x="256" y="160">Generative AI</text>
<text class="t-small" x="256" y="178">writes something new</text>
<path class="s-line" d="M394 68H436" marker-end="url(#g5g-h)"/>
<path class="s-line" d="M394 164H436" marker-end="url(#g5g-h)"/>
<rect class="s-out a-glow" x="440" y="40" width="176" height="56" style="--at: 1s"/>
<text class="t-strong" x="452" y="64">complaint · urgent</text>
<text class="t-small" x="452" y="82">topic: delivery</text>
<rect class="s-out a-glow" x="440" y="136" width="176" height="56" style="--at: 4s"/>
<text class="t-strong" x="452" y="160">A drafted reply</text>
<text class="t-small" x="452" y="178">"Sorry to hear that…"</text>
<path class="s-flow" pathLength="100" d="M194 100L244 68H436"/>
<path class="s-flow" pathLength="100" d="M194 130L244 164H436" style="--at: 3s"/>
<text class="t-mono" x="24" y="226">ONE PICKS FROM FIXED ANSWERS · THE OTHER WRITES A NEW ONE</text>
</svg>
</div>
<figcaption><b>Fig. 06</b> <span>The same input, two kinds of output. Traditional AI returns a label or a number from a fixed set. Generative AI returns new content, and there are many acceptable versions of it.</span></figcaption>
</figure>

### Under the hood: learning the border, or learning the shape

Statisticians have a precise way to say this. Most traditional models are **discriminative**: they learn the *border* between kinds of things, and nothing more. A **generative** model learns what each kind of thing *looks like*, the whole shape of the data. Once you know the shape, you can draw new examples from it.

Here's an everyday version. Two people sort apples from oranges. The first has learned one shortcut: "orange skin means orange". That's enough to sort fruit perfectly, but ask them to describe an apple and they can't. The second has learned what apples and oranges are like: their sizes, colours, textures and smells. They can sort fruit too, and they could also sketch you a new apple.

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="g5f-t g5f-d">
<title id="g5f-t">A discriminative model learns the border; a generative model learns the shape</title>
<desc id="g5f-d">Two panels showing the same points of two classes: filled dots for class A in the lower left, hollow circles for class B in the upper right. Left, discriminative: a single line separates the two groups, and that line is all the model knows. Right, generative: an oval is drawn around each group, showing where each class usually lies, and four new points, generated by the model, appear inside the ovals.</desc>
<text class="t-mono" x="24" y="26">DISCRIMINATIVE · LEARNS THE BORDER</text>
<path class="s-line" d="M40 34V212H300"/>
<path class="s-curve a-fit" d="M110 52L240 194" style="--from: 35deg; transform-origin: 175px 123px"/>
<circle class="s-point" cx="84" cy="170" r="5"/>
<circle class="s-point" cx="100" cy="150" r="5"/>
<circle class="s-point" cx="116" cy="176" r="5"/>
<circle class="s-point" cx="126" cy="156" r="5"/>
<circle class="s-point" cx="96" cy="190" r="5"/>
<circle class="s-point" cx="140" cy="176" r="5"/>
<circle class="s-point" cx="106" cy="132" r="5"/>
<circle class="s-mark" cx="200" cy="92" r="5"/>
<circle class="s-mark" cx="226" cy="70" r="5"/>
<circle class="s-mark" cx="246" cy="100" r="5"/>
<circle class="s-mark" cx="214" cy="56" r="5"/>
<circle class="s-mark" cx="262" cy="80" r="5"/>
<circle class="s-mark" cx="186" cy="66" r="5"/>
<circle class="s-mark" cx="250" cy="126" r="5"/>
<text class="t-small" x="56" y="232">Knows: which side is which.</text>
<text class="t-small" x="56" y="250">Can't draw a new example.</text>
<path class="s-faint" d="M320 20V244"/>
<text class="t-mono" x="340" y="26">GENERATIVE · LEARNS EACH SHAPE</text>
<path class="s-line" d="M356 34V212H616"/>
<ellipse class="s-ring" cx="430" cy="162" rx="52" ry="42"/>
<ellipse class="s-ring" cx="542" cy="90" rx="58" ry="50"/>
<circle class="s-point" cx="400" cy="170" r="5"/>
<circle class="s-point" cx="416" cy="150" r="5"/>
<circle class="s-point" cx="432" cy="176" r="5"/>
<circle class="s-point" cx="442" cy="156" r="5"/>
<circle class="s-point" cx="412" cy="190" r="5"/>
<circle class="s-point" cx="456" cy="176" r="5"/>
<circle class="s-point" cx="422" cy="132" r="5"/>
<circle class="s-mark" cx="516" cy="92" r="5"/>
<circle class="s-mark" cx="542" cy="70" r="5"/>
<circle class="s-mark" cx="562" cy="100" r="5"/>
<circle class="s-mark" cx="530" cy="56" r="5"/>
<circle class="s-mark" cx="578" cy="80" r="5"/>
<circle class="s-mark" cx="502" cy="66" r="5"/>
<circle class="s-mark" cx="566" cy="126" r="5"/>
<circle class="s-dot a-late" cx="446" cy="140" r="5"/>
<circle class="s-dot a-late" cx="400" cy="152" r="5" style="--at: 0.4s"/>
<circle class="s-dot a-late" cx="552" cy="86" r="5" style="--at: 0.8s"/>
<circle class="s-dot a-late" cx="522" cy="110" r="5" style="--at: 1.2s"/>
<text class="t-small" x="372" y="232">Knows: where each class lies.</text>
<text class="t-small" x="372" y="250">Can sort, and can draw new ones.</text>
</svg>
</div>
<figcaption><b>Fig. 07</b> <span>Filled dots are class A, hollow circles class B. Left: the border is all a discriminative model learns. Right: a generative model learns the shape of each class, so it can also produce new points (in colour) that fit.</span></figcaption>
</figure>

You can see this with real data. Here are two classic models trained on the 150 iris flowers that come with scikit-learn, three species measured in centimetres. **Logistic regression** is discriminative: it learns borders between the species. **Gaussian naive Bayes** is generative: for each species it learns an average and a spread for every measurement.

```python
import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB

# 150 iris flowers, 3 species, 4 measurements each (in cm)
iris = load_iris()
X_train, X_test, y_train, y_test = train_test_split(
    iris.data, iris.target, test_size=0.3, random_state=0, stratify=iris.target)

# A discriminative model learns only where the borders between species are
border_model = LogisticRegression(max_iter=1000).fit(X_train, y_train)

# A generative model learns what each species looks like: an average and a spread for every measurement
shape_model = GaussianNB().fit(X_train, y_train)

print(f"Discriminative model, accuracy on new flowers: {border_model.score(X_test, y_test):.0%}")
print(f"Generative model, accuracy on new flowers:     {shape_model.score(X_test, y_test):.0%}")

# Only the generative model can also make new examples
rng = np.random.default_rng(3)
species = 0   # setosa
average, spread = shape_model.theta_[species], np.sqrt(shape_model.var_[species])
new_flowers = rng.normal(average, spread, size=(100, 4))
print(f"\n100 new, made-up {iris.target_names[species]} flowers. The first three:")
print("   sepal length, sepal width, petal length, petal width (cm)")
for flower in new_flowers[:3]:
    print("  ", flower.round(1))

votes = border_model.predict(new_flowers)
print("The discriminative model calls", (votes == species).sum(), "of the 100 setosa")
real = iris.data[iris.target == species]
odd = ((new_flowers < real.min(axis=0)) | (new_flowers > real.max(axis=0))).any(axis=1)
print("New flowers with a measurement no real setosa has:", odd.sum(), "of 100")
```

```text
Discriminative model, accuracy on new flowers: 100%
Generative model, accuracy on new flowers:     98%

100 new, made-up setosa flowers. The first three:
   sepal length, sepal width, petal length, petal width (cm)
   [5.8 2.4 1.5 0.2]
   [4.9 3.3 1.1 0.2]
   [4.7 4.8 1.5 0.2]
The discriminative model calls 100 of the 100 setosa
New flowers with a measurement no real setosa has: 18 of 100
```

Three lessons in a few lines:

1. **For sorting, the discriminative model is at least as good.** It got all 45 test flowers right; the generative one missed one. When you only need a decision, learning just the border is the efficient choice. That's a big reason traditional models remain everywhere.
2. **Only the generative model can create.** It produced 100 new setosa flowers, and the other model agrees every one of them looks like a setosa.
3. **Creating is harder than sorting.** 18 of the 100 made-up flowers have a measurement no real setosa has. The third one, with a sepal 4.8 cm wide, is wider than any of the 50 real ones (the widest is 4.4 cm). This simple model treats each measurement separately, so it can combine them in unrealistic ways. Bigger generative models make the same kind of mistake in subtler ways, like a hand with six fingers in an early AI image.

### Side by side

| | Traditional AI | Generative AI |
|---|---|---|
| **Main job** | Classify, predict, rank, detect | Create text, images, audio, video, code |
| **Output** | A label, a number or a ranking, from a fixed set | New content, with countless acceptable versions |
| **Typical model** | Rules, decision trees, logistic regression, small neural networks | Large Transformers and diffusion models with billions of weights |
| **Training data** | Your own labelled examples, often thousands | Huge, mostly unlabelled collections of text, images and code |
| **Who trains it** | Often you, on a laptop or one server | Usually a large company; you use it through an app or API, or adapt it |
| **Cost per answer** | Tiny: often well under a millisecond | Much higher: seconds of work on specialised chips |
| **How you measure it** | Accuracy against known answers | Harder: there's no single right answer, so people use benchmarks, side-by-side ratings and human review |
| **Typical mistakes** | Wrong label, wrong number | Fluent but false content, which is harder to spot |
| **Same input, same output?** | Yes | Often not, unless you fix the temperature and seed |
| **Explaining its decisions** | Often possible, especially for rules and trees | Very hard |
| **Flexibility** | One model, one task | One model, thousands of tasks, steered by the prompt |

### Where each one shines

| Task | Better fit | Why |
|---|---|---|
| Spotting fraudulent card payments | Traditional | Millions of fast, yes-or-no decisions that must be consistent and auditable |
| Forecasting next month's sales | Traditional | A number from a table of past data: [classic territory](/blog/day-4-deep-learning/#when-to-use-deep-learning-and-when-not-to) |
| Approving or refusing a loan | Traditional | Decisions that must be explained and checked for fairness |
| Recommending films or products | Traditional | Ranking from past behaviour, at enormous scale |
| Drafting emails, reports and summaries | Generative | The output is new text |
| Explaining a topic at the right level | Generative | It can adapt its words to the reader |
| Writing and explaining code | Generative | Code is text with strict patterns |
| Making images for a presentation | Generative | The output is a new picture |
| Answering customer questions | **Both** | Traditional AI routes and checks; generative AI writes the answer |

A good rule of thumb: **if the answer is a choice or a number, start with traditional AI. If the answer is a piece of content, consider generative AI.**

### They work best together

Most real products are not one or the other. They are pipelines, with each kind of AI doing the job it's best at. A customer-support system might look like this:

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 206" role="img" aria-labelledby="g5h-t g5h-d">
<title id="g5h-t">Traditional and generative AI in one customer-support pipeline</title>
<desc id="g5h-d">Five boxes in a row. A message arrives. Traditional AI classifies its topic and urgency. The system looks up the customer's order records. Generative AI drafts a reply using those records. A person checks the draft and sends it. Labels underneath mark the classify step as traditional AI and the draft step as generative AI.</desc>
<defs><marker id="g5h-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">ONE PRODUCT, BOTH KINDS OF AI</text>
<rect class="s-box a-glow" x="24" y="56" width="104" height="64"/>
<text class="t-strong" x="36" y="82">Message</text>
<text class="t-small" x="36" y="102">arrives</text>
<rect class="s-box a-glow" x="146" y="56" width="104" height="64" style="--at: 1.2s"/>
<text class="t-strong" x="158" y="82">Classify</text>
<text class="t-small" x="158" y="102">topic, urgency</text>
<rect class="s-box a-glow" x="268" y="56" width="104" height="64" style="--at: 2.4s"/>
<text class="t-strong" x="280" y="82">Look up</text>
<text class="t-small" x="280" y="102">order records</text>
<rect class="s-key a-glow" x="390" y="56" width="104" height="64" style="--at: 3.6s"/>
<text class="t-strong" x="402" y="82">Draft</text>
<text class="t-small" x="402" y="102">a reply</text>
<rect class="s-out a-glow" x="512" y="56" width="104" height="64" style="--at: 4.8s"/>
<text class="t-strong" x="524" y="82">Check</text>
<text class="t-small" x="524" y="102">a person sends</text>
<path class="s-line" d="M128 88H142" marker-end="url(#g5h-h)"/>
<path class="s-line" d="M250 88H264" marker-end="url(#g5h-h)"/>
<path class="s-line" d="M372 88H386" marker-end="url(#g5h-h)"/>
<path class="s-line" d="M494 88H508" marker-end="url(#g5h-h)"/>
<path class="s-flow" pathLength="100" d="M24 136H616"/>
<path class="s-faint" d="M24 136H616"/>
<text class="t-mono t-mid" x="198" y="160">TRADITIONAL AI</text>
<text class="t-mono t-mid" x="320" y="160">A DATABASE</text>
<text class="t-mono t-mid" x="442" y="160">GENERATIVE AI</text>
<text class="t-mono t-mid" x="564" y="160">A HUMAN</text>
<text class="t-small" x="24" y="194">Each step does what it's best at: decide, fetch the facts, write, and check.</text>
</svg>
</div>
<figcaption><b>Fig. 08</b> <span>A typical design. The classifier is fast and predictable, the database supplies real facts, the generative model writes, and a person stays in charge of what goes out.</span></figcaption>
</figure>

Notice the third step. The generative model is given the customer's real order records before it writes, so it doesn't have to invent them. Feeding a model the facts it needs is the idea behind **RAG**, which you'll meet on Day 7. Letting the model take steps like the lookup itself is the idea behind **agents**, on Day 8.

You see the same partnership in other places:

| Product | Traditional AI part | Generative AI part |
|---|---|---|
| Email | Spam filter, sorting into folders | Suggested replies, summaries of long threads |
| Phone camera | Face detection, scene recognition | Removing an object and filling the gap |
| Online shop | Recommendations, fraud checks | Product descriptions, a shopping assistant that chats |
| Search engine | Ranking the pages | A written summary at the top |
| Coding tools | Linters and tests that flag problems | Writing and explaining the code |

### Is generative AI replacing traditional AI?

No, and the iris example shows why. When you only need a decision, a small traditional model is usually cheaper, faster, more predictable and easier to explain. A fraud system checking thousands of payments a second can't wait several seconds per payment, or give a different verdict each time.

What *has* changed is how people build things. A task that once needed its own labelled data and its own trained model, such as sorting support emails by topic, can now often be done with a general-purpose model and a well-written prompt. Teams frequently start that way, then switch to a small, trained model once the task is clear and the volume is high.

Adoption has grown quickly on both fronts. In McKinsey's 2025 global survey, **88%** of organisations said they regularly used AI in at least one part of their business, up from 78% a year earlier, and the 2026 survey put it at nearly nine in ten. Fewer than half (44% in 2026) said they were scaling AI across the whole organisation.

### How to choose

| Ask yourself | If yes… |
|---|---|
| Is the answer one of a fixed set of options, or a number? | Traditional AI |
| Must every decision be explained, audited or exactly repeatable? | Traditional AI, or rules |
| Do you need millions of answers quickly and cheaply? | Traditional AI |
| Is the answer a piece of text, an image, code or speech? | Generative AI |
| Does the task change a lot, so a fixed model would keep needing retraining? | Generative AI, steered by prompts |
| Do you have very little labelled data? | Try a generative model with a few examples in the prompt |
| Would a wrong answer be costly or dangerous? | Either way, keep a person in the loop and check the output |

### Common mix-ups

| Mix-up | What's actually true |
|---|---|
| "Traditional AI means old, rule-based AI." | It includes rules, but most of it today is machine learning and deep learning, like Days 3 and 4. |
| "Generative AI is a different technology from machine learning." | It *is* machine learning: deep networks trained on data, with a loss and gradient descent, as in Day 4. |
| "Generative means unsupervised." | Pre-training uses the text itself as the answer key (self-supervised), and fine-tuning is supervised. See [Day 3](/blog/day-3-machine-learning/#how-chatgpt-style-models-combine-them). |
| "If it's in a chatbot, it's generative." | Many chatbots before 2022 picked from pre-written answers. They were traditional AI with a chat window. |
| "Generative AI is always more accurate because it's newer." | On classification and prediction, a focused traditional model is often as good or better, and much cheaper. |
| "Discriminative models can't use deep learning." | Most image classifiers, like Day 4's digit reader, are deep *and* discriminative. Deep is about the layers; generative is about the job. |

---

## Day 5 in one minute

* **Generative AI** creates new content, such as text, images, audio, video and code, from patterns it learned in huge amounts of data.
* It works in two stages: **learn** the patterns once, then **generate** on demand, steered by a **prompt**.
* **Text** is written one token at a time by predicting what comes next. **Temperature** controls how adventurous each pick is.
* Language models become helpful assistants through **pre-training**, **fine-tuning** and **human feedback**.
* Most **images** are made by **diffusion**: start from random noise and remove it step by step, guided by the prompt. **GANs** pit a forger against a detective.
* **Code** is text with strict patterns. AI-written code is a useful first draft, and it needs tests like any other code.
* Generative AI can **hallucinate**, copy, mislead and be misused. The EU's AI Act now requires AI-made content to be marked and deepfakes to be disclosed.
* **Traditional AI** classifies, predicts, ranks and detects; **generative AI** creates. Discriminative models learn the border; generative models learn the shape.
* Most real products **combine both**: traditional AI to decide and check, generative AI to write.

## Test yourself

Click a question to see the answer.

<details>
<summary>1. In one sentence, what makes AI "generative"?</summary>
<p>It produces new content, such as text, images, audio or code, by following patterns it learned from many examples, instead of choosing from a fixed list of answers.</p>
</details>
<details>
<summary>2. In Example 1, the generator wrote "the dog sat on the fence", which was not in its training text. How did it manage that?</summary>
<p>It had learned which words follow which: "sat" is followed by "on", "on" by "the", and "the" can be followed by "fence". Stitching those learned pairs together produced a new sentence. It looks only one word back, which is also why it wrote nonsense like "the cat watched the cat chased the dog".</p>
</details>
<details>
<summary>3. What happens to a chatbot's answers if you turn the temperature down to nearly zero?</summary>
<p>It almost always picks the most likely next token, so its answers become focused, predictable and nearly identical each time. That suits facts and code, but the writing can feel flat and repetitive.</p>
</details>
<details>
<summary>4. Describe how a diffusion model makes a picture.</summary>
<p>It starts from pure random noise. At each step it guesses which part of the image is noise and removes a little of it, guided by the text prompt. After a few dozen steps a clean picture that matches the prompt is left.</p>
</details>
<details>
<summary>5. Why can a chatbot state something false with total confidence?</summary>
<p>It is trained to produce likely-sounding text, not to check facts. When the most likely-sounding answer is wrong, nothing inside the model flags it. This is called a hallucination. Giving it trusted documents and checking its sources both help.</p>
</details>
<details>
<summary>6. A bank wants to flag suspicious card payments within milliseconds. Traditional or generative AI, and why?</summary>
<p>Traditional AI. The answer is yes or no, it must be fast and cheap for millions of payments, and decisions must be consistent and explainable. A generative model would be slower, costlier and could give different answers to the same payment.</p>
</details>
<details>
<summary>7. What is the difference between a discriminative and a generative model? Use the iris example.</summary>
<p>A discriminative model learns only the borders between classes. Logistic regression sorted the flowers perfectly but can't describe a flower. A generative model learns what each class looks like. Naive Bayes sorted almost as well, and could also make up 100 new setosa flowers, though 18 of them had a measurement no real setosa has.</p>
</details>

---

**Next: [Day 6: Large Language Models](/blog/day-6-large-language-models/).** What an LLM really is, and how models like ChatGPT understand and generate human language.
