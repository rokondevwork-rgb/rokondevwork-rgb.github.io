---
title: "Day 4: Deep Learning — How Neural Networks Work, and How Machines Learn Like Humans"
description: "What deep learning is and why depth matters: how a neural network turns inputs into an answer, why it needs activation functions, and how backpropagation trains it, with a network built and trained from scratch in Python. Then the brain cells that inspired it all, the perceptron that learned from its mistakes, and how far 'learning like humans' really goes."
pubDate: 2026-12-28T13:30:00+06:00
category: ai-series
tags: ["AI", "Deep Learning", "Neural Networks", "Beginners", "Python"]
draft: false
---

This is **Day 4** of the series. [Day 1](/blog/day-1-introduction-to-ai/) introduced AI, [Day 2](/blog/day-2-understanding-ai/) built a single artificial neuron, and [Day 3](/blog/day-3-machine-learning/) covered machine learning. Today is about **deep learning**, the kind of machine learning behind face unlock, voice typing and chatbots:

1. [**What is deep learning?**](#07--what-is-deep-learning-how-neural-networks-work) What makes it "deep", how a network turns numbers into an answer, and how it trains itself.
2. [**Neural networks explained**](#08--neural-networks-explained-how-machines-learn-like-humans) The brain cells that inspired them, the first network that learned from its own mistakes, and how far "learning like humans" really goes.

There are four short Python examples. Each one runs as it is, and every output shown is real. One needs NumPy (`pip install numpy`) and one needs scikit-learn (`pip install scikit-learn`). You can skip all the code and still follow the whole day.

---

## 07 · What is deep learning? How neural networks work

**Deep learning** is machine learning with neural networks that have many layers. Each layer turns what it receives into a slightly more useful description, and the network works out those descriptions from the data by itself.

You saw where it sits in [Day 1's Fig. 02](/blog/day-1-introduction-to-ai/#ai-machine-learning-deep-learning-and-generative-ai): deep learning is one part of machine learning, which is one part of AI. Everything from Day 3 still applies. A deep network learns from examples, it has parameters (its weights) and hyperparameters (such as how many layers it has), and it has to generalise to data it has never seen.

### Why "deep"?

"Deep" counts layers. It says nothing about how wise the network is. A network with no hidden layer, or just one, is called **shallow**. One with many hidden layers is **deep**.

| | Shallow network | Deep network |
|---|---|---|
| Hidden layers | None, or one | Several, up to hundreds |
| What it learns easily | Simple patterns | Patterns built out of patterns: edges, then shapes, then objects |
| Example | The perceptron in [Section 08](#the-perceptron-the-first-network-that-learned-from-its-mistakes) | Image recognisers, speech models, chatbots |

Real networks have grown fast:

| Network | Year | Layers | Learned numbers (parameters) |
|---|---|---|---|
| Today's digit reader ([Example 3](#a-real-example-reading-handwritten-digits)) | — | 3 | 8,970 |
| AlexNet, the image model that started the boom | 2012 | 8 | About 60 million |
| ResNet-152, winner of the 2015 ImageNet challenge | 2015 | 152 | About 60 million |
| GPT-3, an early large language model | 2020 | 96 | 175 billion |

Why not one huge layer instead? In 1989 mathematicians proved that a network with a single hidden layer can, in theory, imitate almost any pattern if that layer is wide enough. In practice it would need far too many neurons and far too much data. Depth is more efficient: each layer can reuse the parts the layer before it already found, the way words are built from letters and sentences from words.

### The big difference: who designs the features

In Day 3, the features were things a person decided to measure: hours studied, hours slept. That works for a table. But what should you measure in a photo to tell a cat from a dog? Before 2012, computer-vision experts spent years hand-designing feature detectors for edges, corners and textures, then fed those measurements to a simple model.

Deep learning skips that step. You give the network raw pixels, and its layers learn their own features.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 250" role="img" aria-labelledby="n1-t n1-d">
<title id="n1-t">Classic machine learning versus deep learning</title>
<desc id="n1-d">Top row, classic machine learning: a photo goes to a person who designs features such as edges, colours and ear shape, then to a simple model, which answers cat. Bottom row, deep learning: the photo goes straight into a deep network whose layers learn edges, then shapes, then parts by themselves, and the network answers cat.</desc>
<defs><marker id="n1-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">CLASSIC MACHINE LEARNING</text>
<rect class="s-box" x="24" y="40" width="92" height="56"/>
<text class="t-strong t-mid" x="70" y="64">Photo</text>
<text class="t-small t-mid" x="70" y="82">raw pixels</text>
<path class="s-line" d="M116 68H146" marker-end="url(#n1-h)"/>
<rect class="s-box a-glow" x="150" y="40" width="200" height="56" style="--at: 0.4s"/>
<text class="t-strong" x="164" y="64">A person designs features</text>
<text class="t-small" x="164" y="82">edges, colours, ear shape…</text>
<path class="s-line" d="M350 68H380" marker-end="url(#n1-h)"/>
<rect class="s-box" x="384" y="40" width="120" height="56"/>
<text class="t-strong t-mid" x="444" y="64">Simple model</text>
<text class="t-small t-mid" x="444" y="82">e.g. a tree</text>
<path class="s-line" d="M504 68H534" marker-end="url(#n1-h)"/>
<rect class="s-out" x="538" y="40" width="78" height="56"/>
<text class="t-strong t-mid" x="577" y="73">Cat</text>
<path class="s-flow" pathLength="100" d="M116 68H534"/>
<text class="t-mono" x="24" y="140">DEEP LEARNING</text>
<rect class="s-box" x="24" y="152" width="92" height="72"/>
<text class="t-strong t-mid" x="70" y="184">Photo</text>
<text class="t-small t-mid" x="70" y="202">raw pixels</text>
<path class="s-line" d="M116 188H146" marker-end="url(#n1-h)"/>
<rect class="s-key" x="150" y="152" width="354" height="72"/>
<text class="t-strong" x="164" y="174">The network learns the features itself</text>
<rect class="s-box a-glow" x="164" y="186" width="100" height="28" style="--at: 1.6s"/>
<text class="t-small t-mid" x="214" y="205">layer 1: edges</text>
<rect class="s-box a-glow" x="277" y="186" width="100" height="28" style="--at: 2.4s"/>
<text class="t-small t-mid" x="327" y="205">layer 2: shapes</text>
<rect class="s-box a-glow" x="390" y="186" width="100" height="28" style="--at: 3.2s"/>
<text class="t-small t-mid" x="440" y="205">layer 3: parts</text>
<path class="s-line" d="M504 188H534" marker-end="url(#n1-h)"/>
<rect class="s-out" x="538" y="152" width="78" height="72"/>
<text class="t-strong t-mid" x="577" y="193">Cat</text>
<path class="s-flow" pathLength="100" d="M116 188H534" style="--at: 1.2s"/>
</svg>
</div>
<figcaption><b>Fig. 01</b> <span>In classic machine learning a person decides what to measure. In deep learning the layers find their own features, which is the step that used to take experts years.</span></figcaption>
</figure>

| | Classic machine learning | Deep learning |
|---|---|---|
| Input | Features people chose and measured | Raw data: pixels, sound waves, text |
| Who finds the features | People | The network, layer by layer |
| Data needed | A few hundred or thousand examples can be enough | Usually many thousands to millions |
| Computing power | A laptop | Often GPUs, sometimes thousands of them |
| Can you see why it answered? | Often yes | Hard: the answer comes from millions of numbers |
| Best at | Tables of data: prices, risk, sales | Images, sound, language, video |

### Why it took off in 2012

Neural networks are old: the first artificial neuron was described in 1943. As [Day 1's history](/blog/day-1-introduction-to-ai/#20122017-the-deep-learning-revolution) told, they only beat everything else in 2012, when AlexNet won the ImageNet image-recognition challenge with an error rate of about 15%, against 26% for the next best entry. Three things had finally come together:

| Ingredient | What changed |
|---|---|
| **Data** | The ImageNet challenge offered about 1.2 million labelled photos in 1,000 categories, far more than earlier data sets |
| **Computing power** | GPUs, the graphics chips built for games, turned out to be ideal for the millions of multiply-and-add steps a network needs |
| **Better methods** | Simpler activation functions such as ReLU, and tricks such as dropout, made deep networks trainable |

### How a neural network works, step by step

Day 2 worked through [one neuron](/blog/day-2-understanding-ai/#step-4-from-one-line-to-a-neural-network): multiply each input by a weight, add them up with a bias, then apply an activation function. A network is just many of those, arranged in layers.

Our running example is a famous small puzzle called **XOR** ("exclusive or"). It has two inputs, each 0 or 1, and the answer is 1 when *exactly one* input is 1. You have used XOR without knowing it: a staircase light with a switch at the top and another at the bottom. Flip either switch and the light changes, so whether it's on depends on the two switches being different.

| Input 1 | Input 2 | XOR answer |
|---|---|---|
| 0 | 0 | 0 |
| 0 | 1 | 1 |
| 1 | 0 | 1 |
| 1 | 1 | 0 |

XOR looks trivial, but a single neuron *cannot* learn it, as [Section 08 will show](#the-perceptron-the-first-network-that-learned-from-its-mistakes). It takes a hidden layer. Here is a tiny network that solves it, with the weights set by hand so you can follow every number:

**Step 1: the inputs arrive as numbers.** As [Day 2 showed](/blog/day-2-understanding-ai/#step-1-everything-becomes-numbers), everything becomes numbers first: pixels, sounds, words. Here it's simply 1 and 0.

**Step 2: each hidden neuron does its sum.** Hidden neuron 1 asks "is at least one input on?", and hidden neuron 2 asks "are both inputs on?":

| Neuron | Weighted sum + bias, for inputs (1, 0) | After ReLU |
|---|---|---|
| Hidden 1 | 1 × 1 + 0 × 1 + 0 = 1 | **1**: on |
| Hidden 2 | 1 × 1 + 0 × 1 − 1 = 0 | **0**: off |

**Step 3: the output neuron combines them.** Its weights are 1 for hidden neuron 1 and −2 for hidden neuron 2: 1 × 1 + 0 × (−2) = **1**. So 1 XOR 0 = 1. Passing the numbers from the inputs, through the layers, to the output like this is called the **forward pass**.

```python
def relu(z):
    return max(0, z)

def neuron(inputs, weights, bias):
    # Multiply each input by its weight, add them up with the bias, then apply the activation.
    total = sum(x * w for x, w in zip(inputs, weights)) + bias
    return relu(total)

def xor_network(x1, x2):
    h1 = neuron([x1, x2], [1, 1], 0)    # hidden neuron 1: "at least one input is on"
    h2 = neuron([x1, x2], [1, 1], -1)   # hidden neuron 2: "both inputs are on"
    return h1 - 2 * h2                  # output: the first, unless the second is also true

for x1, x2 in [(0, 0), (0, 1), (1, 0), (1, 1)]:
    print(f"{x1} XOR {x2} = {xor_network(x1, x2)}")
```

```text
0 XOR 0 = 0
0 XOR 1 = 1
1 XOR 0 = 1
1 XOR 1 = 0
```

<figure class="fig" style="--cycle: 6s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="n2-t n2-d">
<title id="n2-t">A forward pass through the XOR network</title>
<desc id="n2-d">Two inputs, 1 and 0, connect to two hidden neurons with weights of 1. Hidden neuron 1 computes ReLU of 1 plus 0 plus a bias of 0, which is 1, so it switches on. Hidden neuron 2 computes ReLU of 1 plus 0 minus 1, which is 0, so it stays off. The output neuron takes hidden neuron 1 times 1 plus hidden neuron 2 times minus 2, which is 1. So 1 XOR 0 equals 1.</desc>
<text class="t-mono t-mid" x="90" y="28">INPUT</text>
<text class="t-mono t-mid" x="300" y="28">HIDDEN LAYER</text>
<text class="t-mono t-mid" x="500" y="28">OUTPUT</text>
<path class="s-edges" d="M112 180L278 180M112 180L278 90"/>
<g class="s-edges a-wave"><path d="M112 90L278 90M112 90L278 180"/></g>
<path class="s-edges" d="M322 180L478 135"/>
<g class="s-edges a-wave" style="--at: 1.2s"><path d="M322 90L478 135"/></g>
<text class="t-tiny" x="190" y="84">×1</text>
<text class="t-tiny" x="134" y="118">×1</text>
<text class="t-tiny" x="134" y="160">×1</text>
<text class="t-tiny" x="190" y="196">×1</text>
<text class="t-tiny" x="392" y="102">×1</text>
<text class="t-tiny" x="392" y="178">×−2</text>
<circle class="s-node s-node--lit" cx="90" cy="90" r="22"/>
<circle class="s-node" cx="90" cy="180" r="22"/>
<circle class="s-node a-node" cx="300" cy="90" r="22" style="--at: 0.8s"/>
<circle class="s-node" cx="300" cy="180" r="22"/>
<circle class="s-node a-node" cx="500" cy="135" r="22" style="--at: 2s"/>
<text class="t-strong t-mid" x="90" y="95">1</text>
<text class="t-strong t-mid" x="90" y="185">0</text>
<text class="t-strong t-mid" x="300" y="95">1</text>
<text class="t-strong t-mid" x="300" y="185">0</text>
<text class="t-strong t-mid" x="500" y="140">1</text>
<text class="t-small t-end" x="60" y="94">input 1</text>
<text class="t-small t-end" x="60" y="184">input 2</text>
<text class="t-small t-mid" x="300" y="56">ReLU(1 + 0 + 0) = 1</text>
<text class="t-small t-mid" x="300" y="222">ReLU(1 + 0 − 1) = 0</text>
<text class="t-small t-mid" x="500" y="178">1×1 + 0×(−2) = 1</text>
<text class="t-strong t-mid a-node-text" x="500" y="204" style="--at: 2s">1 XOR 0 = 1</text>
<text class="t-mono" x="24" y="252">FILLED = A NEURON THAT IS ON · GREY LINES CARRY A 0</text>
</svg>
</div>
<figcaption><b>Fig. 02</b> <span>The forward pass for inputs 1 and 0. Hidden neuron 1 fires, hidden neuron 2 stays quiet, and the output is 1. Try 1 and 1 in your head: both hidden neurons fire, and the output becomes 1 − 2 = 0.</span></figcaption>
</figure>

### Activation functions: the part that makes depth work

What if we left out ReLU? Then every neuron would only multiply and add. Suppose one layer doubles its input and the next layer triples it. Together they just multiply by six, which one layer could do alone. Without activation functions, a network of any depth collapses into a single straight-line model, like Day 2's line. The activation function bends the line, and stacking many bends lets a network trace almost any shape.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 250" role="img" aria-labelledby="n3-t n3-d">
<title id="n3-t">Three common activation functions</title>
<desc id="n3-d">Three small graphs of output against input. Sigmoid is an S-shaped curve that squashes any input to between 0 and 1. Tanh is a similar S-shape that squashes to between minus 1 and 1, centred on zero. ReLU is flat at zero for negative inputs and rises in a straight line for positive inputs.</desc>
<text class="t-strong" x="24" y="34">Sigmoid</text>
<text class="t-mono" x="24" y="52">SQUASHES TO 0…1</text>
<path class="s-faint" d="M24 118H174M99 66V170"/>
<text class="t-tiny" x="104" y="76">1</text>
<text class="t-tiny" x="104" y="168">−1</text>
<path class="s-curve a-draw" pathLength="100" d="M24.0 117.1 L34.0 116.5 L44.0 115.6 L54.0 114.0 L64.0 111.6 L69.0 109.9 L74.0 108.0 L79.0 105.7 L84.0 103.1 L89.0 100.3 L94.0 97.2 L99.0 94.0 L104.0 90.8 L109.0 87.7 L114.0 84.9 L119.0 82.3 L124.0 80.0 L129.0 78.1 L134.0 76.4 L144.0 74.0 L154.0 72.4 L164.0 71.5 L174.0 70.9"/>
<text class="t-small" x="24" y="196">Turns a score into a probability.</text>
<text class="t-small" x="24" y="214">Common at the output.</text>
<text class="t-strong" x="232" y="34">Tanh</text>
<text class="t-mono" x="232" y="52">SQUASHES TO −1…1</text>
<path class="s-faint" d="M232 118H382M307 66V170"/>
<text class="t-tiny" x="312" y="76">1</text>
<text class="t-tiny" x="312" y="168">−1</text>
<path class="s-curve a-draw" pathLength="100" d="M232.0 166.0 L242.0 165.9 L252.0 165.7 L262.0 165.2 L267.0 164.7 L272.0 163.8 L277.0 162.2 L282.0 159.8 L287.0 155.8 L292.0 149.9 L297.0 141.4 L302.0 130.5 L307.0 118.0 L312.0 105.5 L317.0 94.6 L322.0 86.1 L327.0 80.2 L332.0 76.2 L337.0 73.8 L342.0 72.2 L347.0 71.3 L352.0 70.8 L362.0 70.3 L372.0 70.1 L382.0 70.0" style="--at: 1s"/>
<text class="t-small" x="232" y="196">Like sigmoid, but centred on 0.</text>
<text class="t-small" x="232" y="214">Used in Example 2's hidden layer.</text>
<text class="t-strong" x="440" y="34">ReLU</text>
<text class="t-mono" x="440" y="52">NEGATIVE → 0</text>
<path class="s-faint" d="M440 118H590M515 66V170"/>
<path class="s-curve a-draw" pathLength="100" d="M440 118H515L590 70" style="--at: 2s"/>
<text class="t-small" x="440" y="196">Simple and fast to compute.</text>
<text class="t-small" x="440" y="214">The usual choice for hidden layers.</text>
<text class="t-mono" x="24" y="242">FLAT AXIS: INPUT FROM −4 TO 4 · UPRIGHT AXIS: OUTPUT</text>
</svg>
</div>
<figcaption><b>Fig. 03</b> <span>Three activation functions. Each one bends the straight line a neuron would otherwise produce. ReLU is drawn with a gentler slope so it fits the same box.</span></figcaption>
</figure>

| Activation | What it does | Where it's used |
|---|---|---|
| **ReLU** | Keeps positive numbers, turns negative ones into 0 | Hidden layers of most modern networks |
| **Sigmoid** | Squashes any number to between 0 and 1 | The output, when the answer is yes or no |
| **Tanh** | Squashes any number to between −1 and 1 | Hidden layers of smaller or older networks |
| **Softmax** | Turns a list of scores into probabilities that add up to 100% | The output, when there are several possible answers |

Softmax is worth one example, because you see its results everywhere. Say a network's last layer gives the scores 2.0 for cat, 1.0 for dog and 0.1 for rabbit. Softmax turns those into **66% cat, 24% dog and 10% rabbit**. The highest score still wins, but now the answers read as probabilities.

### How a network trains itself

In Example 1, I chose the weights by hand. Real networks have thousands to billions of weights, and nobody could set them by hand. Instead the network starts with random weights and improves them, over and over, in a four-step loop:

1. **Forward pass.** Run some examples through the network and get its predictions.
2. **Loss.** Measure how wrong the predictions are with one number, the loss, exactly as in [Day 2](/blog/day-2-understanding-ai/#step-3-learning-means-turning-the-knobs).
3. **Backward pass.** Work out how much each weight added to that loss. This is **backpropagation**.
4. **Update.** Nudge every weight a little in the direction that lowers the loss. This is gradient descent from Day 2.

Backpropagation is the clever part. Think of a group project that got a bad mark. The feedback goes first to whoever wrote the final draft, and they pass their share back to the people whose sections they used, and so on, until everyone knows how much their part mattered. Backpropagation does the same with the error, starting at the output and moving backwards one layer at a time. The maths behind it is the chain rule from calculus, and libraries such as PyTorch and TensorFlow do it for you automatically.

| Word | Meaning |
|---|---|
| **Epoch** | One full pass through all the training examples |
| **Batch** | A small group of examples processed together before one update, for example 32 photos |
| **Learning rate** | How big each nudge is: too big and training jumps around, too small and it crawls |
| **Weights and biases** | The numbers the network learns, also called its parameters |

Here is the whole loop, written out with NumPy. The network has 2 inputs, a hidden layer of 4 neurons and 1 output, and it starts out knowing nothing:

```python
import numpy as np

# The four XOR cases and their answers
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]])
y = np.array([[0], [1], [1], [0]])

rng = np.random.default_rng(1)
W1 = rng.normal(size=(2, 4))   # weights from 2 inputs to 4 hidden neurons
b1 = np.zeros(4)
W2 = rng.normal(size=(4, 1))   # weights from 4 hidden neurons to 1 output
b2 = np.zeros(1)

def sigmoid(z):
    return 1 / (1 + np.exp(-z))

learning_rate = 1.0
for epoch in range(1, 2001):
    # 1. Forward pass: inputs -> hidden layer -> output
    h = np.tanh(X @ W1 + b1)
    p = sigmoid(h @ W2 + b2)

    # 2. Loss: how wrong are the predictions? (cross-entropy)
    loss = -np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))

    # 3. Backward pass: how much did each weight add to the error?
    d_out = (p - y) / len(X)
    d_W2 = h.T @ d_out
    d_b2 = d_out.sum(axis=0)
    d_hidden = (d_out @ W2.T) * (1 - h ** 2)
    d_W1 = X.T @ d_hidden
    d_b1 = d_hidden.sum(axis=0)

    # 4. Update: nudge every weight a little downhill
    W2 -= learning_rate * d_W2
    b2 -= learning_rate * d_b2
    W1 -= learning_rate * d_W1
    b1 -= learning_rate * d_b1

    if epoch in (1, 10, 100, 500, 1000, 2000):
        print(f"epoch {epoch:>4}  loss {loss:.4f}  predictions {p.ravel().round(2)}")
```

```text
epoch    1  loss 0.6712  predictions [0.5  0.66 0.46 0.55]
epoch   10  loss 0.6091  predictions [0.4  0.65 0.46 0.51]
epoch  100  loss 0.0385  predictions [0.01 0.96 0.96 0.06]
epoch  500  loss 0.0052  predictions [0.   0.99 0.99 0.01]
epoch 1000  loss 0.0024  predictions [0. 1. 1. 0.]
epoch 2000  loss 0.0012  predictions [0. 1. 1. 0.]
```

At epoch 1 the predictions are close to coin flips. By epoch 100 the network has found XOR, and after that it only grows more confident. Nobody told it to build an "at least one" neuron and a "both" neuron. It found its own way to split the problem.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 260" role="img" aria-labelledby="n4-t n4-d">
<title id="n4-t">The training loop, and the real loss from Example 2</title>
<desc id="n4-d">Left: four steps in a loop. Forward pass makes a prediction, loss measures how wrong it is, the backward pass shares out the blame, and the update nudges every weight, then the loop repeats. Right: the loss from Example 2 over the first 200 epochs. It starts at 0.67, falls steeply between epochs 20 and 60, and is 0.04 by epoch 100. A dashed line at 0.35 marks where a run with a different random start got stuck.</desc>
<defs><marker id="n4-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">ONE TRAINING STEP</text>
<path class="s-orbit" pathLength="100" d="M92 65H252V185H92Z"/>
<rect class="s-box a-glow" x="24" y="40" width="136" height="50"/>
<text class="t-strong" x="36" y="61">1 · Forward pass</text>
<text class="t-small" x="36" y="79">make predictions</text>
<rect class="s-box a-glow" x="184" y="40" width="136" height="50" style="--at: 2s"/>
<text class="t-strong" x="196" y="61">2 · Loss</text>
<text class="t-small" x="196" y="79">measure how wrong</text>
<rect class="s-key a-glow" x="184" y="160" width="136" height="50" style="--at: 4s"/>
<text class="t-strong" x="196" y="181">3 · Backward pass</text>
<text class="t-small" x="196" y="199">share out the blame</text>
<rect class="s-box a-glow" x="24" y="160" width="136" height="50" style="--at: 6s"/>
<text class="t-strong" x="36" y="181">4 · Update</text>
<text class="t-small" x="36" y="199">nudge every weight</text>
<path class="s-line" d="M160 65H180" marker-end="url(#n4-h)"/>
<path class="s-line" d="M252 90V156" marker-end="url(#n4-h)"/>
<path class="s-line" d="M184 185H164" marker-end="url(#n4-h)"/>
<path class="s-line" d="M92 160V94" marker-end="url(#n4-h)"/>
<text class="t-mono t-mid" x="172" y="122">REPEAT</text>
<text class="t-tiny t-mid" x="172" y="138">THOUSANDS OF TIMES</text>
<text class="t-mono" x="364" y="28">LOSS ↑ · EXAMPLE 2</text>
<path class="s-line" d="M356 34V214H612"/>
<text class="t-tiny t-mid" x="356" y="228">0</text>
<text class="t-tiny t-mid" x="481" y="228">100</text>
<text class="t-tiny t-mid" x="606" y="228">200</text>
<text class="t-mono t-end" x="612" y="248">EPOCH →</text>
<path class="s-err" d="M356 129.6H606"/>
<text class="t-small t-end" x="606" y="122">a run that got stuck: 0.35</text>
<path class="s-curve a-draw" pathLength="100" d="M357.2 51.0 L362.2 57.3 L368.5 66.1 L381.0 94.1 L393.5 132.6 L406.0 164.9 L418.5 182.7 L431.0 192.0 L456.0 200.7 L481.0 204.7 L543.5 208.7 L606.0 210.4"/>
<path class="s-pts" d="M357.2 51h0M481 204.7h0M606 210.4h0"/>
<text class="t-small" x="368" y="52">0.67 at the start</text>
<text class="t-small t-mid" x="481" y="194">0.04</text>
<text class="t-small t-end" x="606" y="198">0.015</text>
</svg>
</div>
<figcaption><b>Fig. 04</b> <span>Every training step goes round the same loop. On the right is the real loss from Example 2: almost flat for 20 epochs, then a steep drop as the network finds the pattern.</span></figcaption>
</figure>

**Training doesn't always work.** I first ran Example 2 with `default_rng(0)` instead of `default_rng(1)`, a different random start. That run got stuck at a loss of 0.35, sure about two of the four cases and 50/50 on the other two, and it never got out. It had settled in a small valley that wasn't the lowest one, called a **local minimum**. Seven of the eight random starts I tried solved XOR. Real projects deal with this using better optimisers, larger networks and several training runs.

### A real example: reading handwritten digits

XOR has four examples. Here is a network doing a real job. scikit-learn includes 1,797 small scans of handwritten digits, each 8 × 8 pixels. We train on three quarters of them and test on the rest:

```python
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.neural_network import MLPClassifier

# 1,797 handwritten digits, each an 8 x 8 grid of pixel values from 0 to 16
digits = load_digits()
X_train, X_test, y_train, y_test = train_test_split(
    digits.data / 16, digits.target, test_size=0.25, random_state=0)

# 64 inputs -> two hidden layers of 64 neurons -> 10 outputs, one per digit
net = MLPClassifier(hidden_layer_sizes=(64, 64), max_iter=500, random_state=0)
net.fit(X_train, y_train)

print("Weights and biases learned:", sum(w.size for w in net.coefs_) + sum(b.size for b in net.intercepts_))
print(f"Accuracy on {len(X_test)} digits it never saw: {net.score(X_test, y_test):.1%}")

# The test image the network is least sure about
probs = net.predict_proba(X_test)
i = probs.max(axis=1).argmin()
top = probs[i].argsort()[::-1][:3]
print("Hardest test image is really a", y_test[i])
print("Network's top 3 guesses:", ", ".join(f"{d} ({probs[i][d]:.0%})" for d in top))
```

```text
Weights and biases learned: 8970
Accuracy on 450 digits it never saw: 98.0%
Hardest test image is really a 7
Network's top 3 guesses: 7 (35%), 4 (32%), 1 (29%)
```

The network got 441 of the 450 new digits right. The 8,970 comes from the connections: 64 × 64 + 64 × 64 + 64 × 10 weights, plus one bias for each of the 138 neurons. Look at the hardest image below, and you'll see why the network hesitated.

<figure class="fig" style="--cycle: 6s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="n5-t n5-d">
<title id="n5-t">The digit the network was least sure about</title>
<desc id="n5-d">Left: the real 8 by 8 pixel image from the test set. It is a 7 with a short top stroke and a crossbar, so it also looks like a 4 or a 1. Middle: a network of 64 inputs, two hidden layers of 64 neurons and 10 outputs. Right: the network's three highest probabilities: 7 at 35 percent, 4 at 32 percent and 1 at 29 percent.</desc>
<text class="t-mono" x="24" y="30">REAL TEST IMAGE, 8 × 8</text>
<rect class="s-cell" x="24" y="48" width="176" height="176"/>
<rect class="s-cell s-cell--ink" x="68" y="48" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="90" y="48" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="112" y="48" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="68" y="70" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="90" y="70" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="112" y="70" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="90" y="92" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="112" y="92" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="68" y="114" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="90" y="114" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="112" y="114" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="134" y="114" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="156" y="114" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="46" y="136" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="68" y="136" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="90" y="136" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="112" y="136" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="68" y="158" width="22" height="22"/>
<rect class="s-cell s-cell--mid" x="90" y="158" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="68" y="180" width="22" height="22"/>
<rect class="s-cell s-cell--ink" x="68" y="202" width="22" height="22"/>
<path class="s-faint" d="M46 48V224M68 48V224M90 48V224M112 48V224M134 48V224M156 48V224M178 48V224M24 70H200M24 92H200M24 114H200M24 136H200M24 158H200M24 180H200M24 202H200"/>
<text class="t-small" x="24" y="246">Really a 7</text>
<text class="t-mono t-mid" x="250" y="30">64 IN</text>
<text class="t-mono t-mid" x="320" y="30">64</text>
<text class="t-mono t-mid" x="390" y="30">64</text>
<text class="t-mono t-mid" x="460" y="30">10 OUT</text>
<g class="s-edges a-wave"><path d="M250 70L320 70M250 70L320 130M250 70L320 190M250 100L320 100M250 100L320 160M250 130L320 70M250 130L320 130M250 130L320 190M250 160L320 100M250 160L320 160M250 190L320 70M250 190L320 130M250 190L320 190"/></g>
<g class="s-edges a-wave" style="--at: 1s"><path d="M320 70L390 70M320 70L390 130M320 100L390 100M320 100L390 190M320 130L390 70M320 130L390 160M320 160L390 100M320 160L390 190M320 190L390 130M320 190L390 160"/></g>
<g class="s-edges a-wave" style="--at: 2s"><path d="M390 70L460 90M390 100L460 90M390 100L460 135M390 130L460 135M390 130L460 180M390 160L460 135M390 160L460 180M390 190L460 180"/></g>
<circle class="s-node s-node--lit" cx="250" cy="70" r="7"/>
<circle class="s-node s-node--lit" cx="250" cy="100" r="7"/>
<circle class="s-node" cx="250" cy="130" r="7"/>
<circle class="s-node s-node--lit" cx="250" cy="160" r="7"/>
<circle class="s-node" cx="250" cy="190" r="7"/>
<circle class="s-node a-node" cx="320" cy="70" r="7" style="--at: 0.6s"/>
<circle class="s-node" cx="320" cy="100" r="7"/>
<circle class="s-node a-node" cx="320" cy="130" r="7" style="--at: 0.6s"/>
<circle class="s-node a-node" cx="320" cy="160" r="7" style="--at: 0.6s"/>
<circle class="s-node" cx="320" cy="190" r="7"/>
<circle class="s-node" cx="390" cy="70" r="7"/>
<circle class="s-node a-node" cx="390" cy="100" r="7" style="--at: 1.6s"/>
<circle class="s-node a-node" cx="390" cy="130" r="7" style="--at: 1.6s"/>
<circle class="s-node" cx="390" cy="160" r="7"/>
<circle class="s-node a-node" cx="390" cy="190" r="7" style="--at: 1.6s"/>
<text class="t-tiny t-mid" x="250" y="216">⋮</text>
<text class="t-tiny t-mid" x="320" y="216">⋮</text>
<text class="t-tiny t-mid" x="390" y="216">⋮</text>
<circle class="s-node a-node" cx="460" cy="90" r="9" style="--at: 2.6s"/>
<circle class="s-node a-node" cx="460" cy="135" r="9" style="--at: 2.6s"/>
<circle class="s-node a-node" cx="460" cy="180" r="9" style="--at: 2.6s"/>
<text class="t-strong" x="482" y="95">7</text>
<rect class="s-fill--key a-grow" x="500" y="81" width="97" height="18" style="--at: 0.4s"/>
<text class="t-small" x="604" y="95">35%</text>
<text class="t-strong" x="482" y="140">4</text>
<rect class="s-fill a-grow" x="500" y="126" width="88" height="18" style="--at: 0.6s"/>
<text class="t-small" x="595" y="140">32%</text>
<text class="t-strong" x="482" y="185">1</text>
<rect class="s-fill a-grow" x="500" y="171" width="80" height="18" style="--at: 0.8s"/>
<text class="t-small" x="587" y="185">29%</text>
<text class="t-small" x="482" y="236">other 7 digits: 3%</text>
</svg>
</div>
<figcaption><b>Fig. 05</b> <span>The real image the network was least sure about. With its short top stroke and the crossbar, a person might also read it as a 4 or a 1. Every other test digit got a clearer vote.</span></figcaption>
</figure>

### The main kinds of deep networks

The networks above are **fully connected**: every neuron in one layer connects to every neuron in the next. Different kinds of data suit different wiring:

| Kind | The idea | Typical uses |
|---|---|---|
| **Fully connected network** (MLP) | Every neuron connects to every neuron in the next layer | Small images like Example 3, tables of data, the final layers of bigger networks |
| **Convolutional network** (CNN) | Small filters slide across an image looking for the same pattern everywhere, such as an edge or an eye | Face unlock, medical scans, self-driving cars |
| **Recurrent network** (RNN, LSTM) | Reads a sequence one step at a time and keeps a memory of what came before | Older speech recognition and translation systems |
| **Transformer** | Every word (or patch of an image) looks at every other one and decides which matter most, called attention | ChatGPT, Claude, Gemini, translation, and many image models too |
| **Autoencoder** | Squeezes data into a short summary, then rebuilds it from that summary | Compression, spotting unusual data |
| **GAN** | Two networks compete: one makes fakes, the other tries to spot them | Realistic images, from 2014 onwards |
| **Diffusion model** | Learns to remove noise from an image step by step, so it can start from pure noise | Today's image generators |

### Problems, and how people handle them

| Problem | What happens | What helps |
|---|---|---|
| **Needs lots of data** | Millions of weights need many examples to learn from | **Transfer learning**: start from a network already trained on a big data set, and retrain only the last layers on your small one |
| **Needs lots of computing** | Training large models takes thousands of chips for weeks | GPUs and AI chips, smaller models, renting from the cloud |
| **Overfitting** | The network memorises its training data | More data, **dropout** (switching off random neurons while training), stopping training early, flipping and rotating training photos |
| **Hard to explain** | The answer comes from millions of numbers | Tools that highlight which pixels or words mattered most, but they are only a partial view |
| **Easily fooled** | In 2014 researchers showed that changes too small for a person to see can make an image network confidently wrong | Training on such tricky examples, and checking important results some other way |
| **Gets stuck** | Training settles in a local minimum, as in our seed 0 run | Better optimisers, several runs |
| **Learns bias** | It copies the patterns in its data, unfair ones included | As in [Day 3](/blog/day-3-machine-learning/#what-makes-learning-go-wrong): data from every group, and testing each group separately |

### When to use deep learning, and when not to

| Deep learning is a good fit when… | Something simpler is better when… |
|---|---|
| The data is images, sound, video or language | The data is a table of numbers and categories: trees and similar models still win there more often than not, as a 2022 study comparing them showed |
| You have lots of examples, or a pretrained network to start from | You have a few hundred examples |
| You have the computing power, or can rent it | You must run on a tiny device, or cheaply at huge scale |
| Accuracy matters more than a full explanation | You must explain every decision, for example a loan refusal |

---

## 08 · Neural networks explained: how machines learn like humans

They are called **neural** networks because the idea came from the brain. So how close are they, really? This section looks at the brain cells that inspired them, the first network that learned from its own mistakes, and where the comparison holds and where it breaks.

### The brain's neurons

Your brain has about **86 billion** nerve cells, called **neurons**. Each one connects to many others, often thousands, through junctions called **synapses**, so there are something like 100 trillion connections in all (the estimates vary a lot). The whole thing runs on about **20 watts**, less than a typical laptop.

A neuron works roughly like this:

1. Its branches, the **dendrites**, collect signals from other neurons.
2. Some connections excite it and some calm it down, and some connections are stronger than others.
3. The **cell body** adds the signals up. If the total passes a threshold, the neuron **fires**: it sends an electrical pulse down its long fibre, the **axon**.
4. At the end of the axon, synapses pass the signal on to the next neurons.

In 1949 the psychologist Donald Hebb suggested how learning happens: when one neuron keeps helping to fire another, the connection between them grows stronger. It's often summed up as "neurons that fire together wire together". Learning, in this picture, means **changing the strength of connections**. That is exactly the idea artificial networks borrowed.

<figure class="fig" style="--cycle: 6s">
<div class="fig-art">
<svg viewBox="0 0 640 270" role="img" aria-labelledby="n6-t n6-d">
<title id="n6-t">A brain cell and an artificial neuron</title>
<desc id="n6-d">Left: a simplified drawing of a brain cell. Branching dendrites collect signals into the cell body, and a long axon carries the signal to synapses at its end. Right: an artificial neuron. Three inputs, each multiplied by a weight, flow into a sum, then through an activation function, to one output. Both add up weighted signals and pass them on if they are strong enough.</desc>
<text class="t-mono" x="24" y="30">A BRAIN CELL (SIMPLIFIED)</text>
<path class="s-line" d="M92 124L52 84L30 74M52 84L44 58M88 135L38 140L22 128M38 140L24 156M92 148L54 194L32 204M54 194L52 222"/>
<path class="s-line" d="M134 135H250M250 135L272 114M250 135L276 135M250 135L272 156"/>
<rect class="s-box" x="146" y="129" width="26" height="12"/>
<rect class="s-box" x="182" y="129" width="26" height="12"/>
<rect class="s-box" x="218" y="129" width="26" height="12"/>
<circle class="s-point" cx="272" cy="114" r="3.5"/>
<circle class="s-point" cx="276" cy="135" r="3.5"/>
<circle class="s-point" cx="272" cy="156" r="3.5"/>
<circle class="s-node a-node" cx="110" cy="135" r="24" style="--at: 0.6s"/>
<path class="s-flow" pathLength="100" d="M30 74L52 84L92 124L110 135H276"/>
<text class="t-small" x="22" y="50">dendrites</text>
<text class="t-small t-mid" x="128" y="184">cell body</text>
<text class="t-small t-mid" x="195" y="120">axon</text>
<text class="t-small t-end" x="296" y="94">synapses</text>
<path class="s-faint" d="M320 24V232"/>
<text class="t-mono" x="340" y="30">AN ARTIFICIAL NEURON</text>
<path class="s-line" d="M378 80L456 126M378 135H454M378 190L456 144M506 135H526M574 135H608"/>
<path class="s-head" d="M606 130L616 135L606 140z"/>
<text class="t-strong t-end" x="370" y="85">x₁</text>
<text class="t-strong t-end" x="370" y="140">x₂</text>
<text class="t-strong t-end" x="370" y="195">x₃</text>
<text class="t-small" x="398" y="84">×w₁</text>
<text class="t-small" x="402" y="128">×w₂</text>
<text class="t-small" x="404" y="194">×w₃</text>
<circle class="s-node a-node" cx="480" cy="135" r="26" style="--at: 0.6s"/>
<text class="t-serif t-mid" x="480" y="144">Σ</text>
<rect class="s-box" x="526" y="115" width="48" height="40"/>
<text class="t-serif t-mid" x="550" y="144">f</text>
<path class="s-flow" pathLength="100" d="M378 80L456 126L480 135H612"/>
<text class="t-small t-mid" x="362" y="232">inputs</text>
<text class="t-small t-mid" x="480" y="182">sum + bias</text>
<text class="t-small t-mid" x="550" y="182">activation</text>
<text class="t-small t-mid" x="596" y="122">out</text>
<text class="t-mono t-mid" x="320" y="258">BOTH ADD UP WEIGHTED SIGNALS AND PASS THEM ON IF THEY ARE STRONG ENOUGH</text>
</svg>
</div>
<figcaption><b>Fig. 06</b> <span>The artificial neuron keeps only the outline of the real one. Weights play the part of connection strengths, and the activation function plays the part of firing.</span></figcaption>
</figure>

| Brain cell | Artificial neuron |
|---|---|
| Dendrites collect signals | Inputs arrive as numbers |
| Strong and weak, exciting and calming connections | Large and small, positive and negative weights |
| The cell body adds up the signals | The weighted sum, plus a bias |
| It fires if the total passes a threshold | The activation function, such as ReLU |
| The axon passes the signal on | The output goes to the next layer |
| Learning strengthens or weakens synapses | Training raises or lowers weights |

### The perceptron: the first network that learned from its mistakes

The first artificial neuron, from 1943, could compute but not learn: a person had to set its weights. In 1958 the psychologist Frank Rosenblatt built the **perceptron**, a single neuron that set its own weights. His Mark I Perceptron machine looked at pictures through a 20 × 20 grid of 400 light sensors.

Its learning rule is simple enough to say in one breath: **make a guess; if it's wrong, move each weight a little toward the right answer; if it's right, change nothing.** That is learning from mistakes, the way a child is corrected when they call a cat a dog. Let's teach it **AND**, which is 1 only when both inputs are 1, and then XOR:

```python
def train_perceptron(examples, epochs=10, learning_rate=1):
    w1, w2, bias = 0, 0, 0
    for epoch in range(1, epochs + 1):
        mistakes = 0
        for (x1, x2), target in examples:
            guess = 1 if w1 * x1 + w2 * x2 + bias > 0 else 0
            error = target - guess              # +1, 0 or -1
            if error:
                mistakes += 1
                # Rosenblatt's rule: move each weight a little toward the right answer
                w1 += learning_rate * error * x1
                w2 += learning_rate * error * x2
                bias += learning_rate * error
        print(f"  epoch {epoch}: {mistakes} wrong, weights ({w1}, {w2}), bias {bias}")
        if mistakes == 0:
            break

AND = [((0, 0), 0), ((0, 1), 0), ((1, 0), 0), ((1, 1), 1)]
XOR = [((0, 0), 0), ((0, 1), 1), ((1, 0), 1), ((1, 1), 0)]

print("AND:")
train_perceptron(AND)
print("XOR:")
train_perceptron(XOR, epochs=6)
```

```text
AND:
  epoch 1: 1 wrong, weights (1, 1), bias 1
  epoch 2: 3 wrong, weights (2, 1), bias 0
  epoch 3: 3 wrong, weights (2, 1), bias -1
  epoch 4: 2 wrong, weights (2, 2), bias -1
  epoch 5: 1 wrong, weights (2, 1), bias -2
  epoch 6: 0 wrong, weights (2, 1), bias -2
XOR:
  epoch 1: 2 wrong, weights (-1, 0), bias 0
  epoch 2: 3 wrong, weights (-1, 0), bias 1
  epoch 3: 4 wrong, weights (-1, 0), bias 1
  epoch 4: 4 wrong, weights (-1, 0), bias 1
  epoch 5: 4 wrong, weights (-1, 0), bias 1
  epoch 6: 4 wrong, weights (-1, 0), bias 1
```

AND is learned in six epochs. Check the final weights: for inputs (1, 1) the sum is 2 + 1 − 2 = 1, which is above 0, so the answer is 1. For (1, 0) it is 2 − 2 = 0, and for (0, 1) it is 1 − 2 = −1, so both answers are 0. Correct.

XOR never gets there. However long you train, it keeps getting cases wrong. The reason is geometric. A single neuron can only split its inputs with **one straight line**: one side means 1, the other means 0. For AND such a line exists. For XOR it doesn't.

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 272" role="img" aria-labelledby="n7-t n7-d">
<title id="n7-t">Why one neuron can learn AND but not XOR</title>
<desc id="n7-d">Left: the four input pairs for AND on a square. Only the pair 1, 1 should give 1. One straight line separates it from the other three, and the line turns into place as the perceptron learns. Right: the four pairs for XOR. The pairs 0, 1 and 1, 0 should give 1, and they sit on opposite corners, so no single straight line can separate them from the other two. Two lines, one for each hidden neuron, mark out a band that contains exactly the two 1 answers.</desc>
<text class="t-mono" x="24" y="24">AND · ONE LINE IS ENOUGH</text>
<path class="s-line" d="M60 40V220H262"/>
<text class="t-tiny t-mid" x="90" y="234">0</text>
<text class="t-tiny t-mid" x="230" y="234">1</text>
<text class="t-tiny t-end" x="52" y="194">0</text>
<text class="t-tiny t-end" x="52" y="74">1</text>
<text class="t-mono t-end" x="262" y="250">INPUT 1 →</text>
<text class="t-mono" x="66" y="40">INPUT 2 ↑</text>
<path class="s-curve a-fit" d="M170 52L262 150" style="--from: -40deg; transform-origin: 216px 101px"/>
<circle class="s-mark" cx="90" cy="190" r="8"/>
<circle class="s-mark" cx="230" cy="190" r="8"/>
<circle class="s-mark" cx="90" cy="70" r="8"/>
<circle class="s-point" cx="230" cy="70" r="8"/>
<text class="t-mono" x="340" y="24">XOR · NO SINGLE LINE WORKS</text>
<path class="s-winter a-late" d="M371 100L441 40L581 160L511 220Z"/>
<path class="s-line" d="M376 40V220H578"/>
<text class="t-tiny t-mid" x="406" y="234">0</text>
<text class="t-tiny t-mid" x="546" y="234">1</text>
<text class="t-tiny t-end" x="368" y="194">0</text>
<text class="t-tiny t-end" x="368" y="74">1</text>
<text class="t-mono t-end" x="578" y="250">INPUT 1 →</text>
<path class="s-line s-dash a-late" d="M371 100L511 220M441 40L581 160"/>
<circle class="s-mark" cx="406" cy="190" r="8"/>
<circle class="s-point" cx="546" cy="190" r="8"/>
<circle class="s-point" cx="406" cy="70" r="8"/>
<circle class="s-mark" cx="546" cy="70" r="8"/>
<path class="s-line s-dash a-late" d="M376 263H400"/>
<text class="t-small a-late" x="408" y="267">two hidden neurons, two lines</text>
<circle class="s-point" cx="30" cy="263" r="5"/>
<text class="t-small" x="40" y="267">answer 1</text>
<circle class="s-mark" cx="118" cy="263" r="5"/>
<text class="t-small" x="128" y="267">answer 0</text>
</svg>
</div>
<figcaption><b>Fig. 07</b> <span>Left: the perceptron's line turns into place and AND is solved. Right: XOR's two 1 answers sit on opposite corners. Two hidden neurons draw two lines, and the band between them holds exactly the 1 answers, just like Example 1.</span></figcaption>
</figure>

In 1969 Marvin Minsky and Seymour Papert published a book, *Perceptrons*, that proved this limit mathematically. Interest and funding for neural networks dropped for years, part of the [first AI winter](/blog/day-1-introduction-to-ai/#19741980-the-first-ai-winter). The fix was known in principle (add hidden layers), but nobody had a good way to train them until **backpropagation** became popular in 1986. That is exactly what Example 2 did: it trained a hidden layer, and XOR fell in about 100 epochs.

### How a network learns like a person

With hidden layers and backpropagation, a network's learning starts to look surprisingly familiar:

| How people learn | How a network learns | In today's examples |
|---|---|---|
| **From examples, not definitions.** A child learns "dog" by seeing dogs, not from a dictionary | It learns from labelled examples, never from a written rule | 1,347 training digits in Example 3, and no description of what a 7 looks like |
| **With practice.** Repeating a skill makes it stick | It sees the same examples many times, once per epoch | 2,000 epochs for XOR |
| **From feedback on mistakes** | The loss says how wrong it was, and backpropagation says what to fix | The loss fell from 0.67 to 0.0012 |
| **In small steps.** Nobody masters piano in one lesson | The learning rate keeps each change small | Too big a rate makes training jump around |
| **Simple ideas first, then ideas built on them** | Early layers learn simple features, later layers combine them | Edges, then parts, then objects (Fig. 08) |
| **By reusing what they know.** A guitarist picks up the ukulele faster | Transfer learning reuses a trained network for a new job | Common practice for photo and language tasks |
| **Without being able to explain it.** You can ride a bike, but can you write down the rules? | Its knowledge is spread across thousands of weights, not written as rules | Example 2's network solved XOR its own way |

The "simple ideas first" row has a real story behind it. In 1959 David Hubel and Torsten Wiesel recorded single neurons in the visual cortex of cats. They found cells that fired for a line at one particular angle, and other cells that combined those into more complex patterns. They shared a Nobel Prize in 1981. Their work inspired Kunihiko Fukushima's *neocognitron* in 1980, and then the convolutional networks Yann LeCun used from 1989 to read handwritten postcodes. When researchers later looked inside trained image networks, they found much the same arrangement: early layers had learned edges and colours, middle layers textures and parts, and the deepest layers whole objects such as faces and wheels.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 252" role="img" aria-labelledby="n8-t n8-d">
<title id="n8-t">Each layer builds on the one before</title>
<desc id="n8-d">Four panels from left to right. Pixels: a grid of numbers with some squares inked. Layer 1: short edges at different angles and small curves. Layer 2: parts made from those edges, such as two eyes, two ears, a nose and whiskers. Layer 3: the parts combined into a whole cat's face.</desc>
<defs><marker id="n8-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="34">PIXELS</text>
<text class="t-mono" x="180" y="34">LAYER 1 · EDGES</text>
<text class="t-mono" x="336" y="34">LAYER 2 · PARTS</text>
<text class="t-mono" x="492" y="34">LAYER 3 · OBJECT</text>
<rect class="s-box a-glow" x="24" y="48" width="130" height="134"/>
<rect class="s-box a-glow" x="180" y="48" width="130" height="134" style="--at: 1.6s"/>
<rect class="s-box a-glow" x="336" y="48" width="130" height="134" style="--at: 3.2s"/>
<rect class="s-box a-glow" x="492" y="48" width="130" height="134" style="--at: 4.8s"/>
<rect class="s-cell" x="39" y="65" width="100" height="100"/>
<rect class="s-cell s-cell--ink" x="39" y="65" width="20" height="20"/>
<rect class="s-cell s-cell--ink" x="119" y="65" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="59" y="85" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="79" y="85" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="99" y="85" width="20" height="20"/>
<rect class="s-cell s-cell--ink" x="59" y="105" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="79" y="105" width="20" height="20"/>
<rect class="s-cell s-cell--ink" x="99" y="105" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="59" y="125" width="20" height="20"/>
<rect class="s-cell s-cell--ink" x="79" y="125" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="99" y="125" width="20" height="20"/>
<rect class="s-cell s-cell--mid" x="79" y="145" width="20" height="20"/>
<path class="s-faint" d="M59 65V165M79 65V165M99 65V165M119 65V165M39 85H139M39 105H139M39 125H139M39 145H139"/>
<path class="s-line" d="M200 80H222M245 69V91M237 88L253 72M201 106L219 124M236 119a9 9 0 0 1 18 0M271 124L289 106M210 140V162M234 151H256M271 147a9 9 0 0 0 18 0"/>
<path class="s-node" d="M354 98L358 66L380 86Z"/>
<path class="s-node" d="M448 98L444 66L422 86Z"/>
<circle class="s-ring" cx="380" cy="118" r="10"/>
<circle class="s-point" cx="380" cy="118" r="4"/>
<circle class="s-ring" cx="422" cy="118" r="10"/>
<circle class="s-point" cx="422" cy="118" r="4"/>
<path class="s-dot" d="M394 144H408L401 153Z"/>
<path class="s-line" d="M352 160L374 163M352 170L374 168M450 160L428 163M450 170L428 168"/>
<path class="s-node" d="M523 106L527 68L551 90Z"/>
<path class="s-node" d="M591 106L587 68L563 90Z"/>
<circle class="s-node" cx="557" cy="124" r="40"/>
<circle class="s-point" cx="543" cy="117" r="5"/>
<circle class="s-point" cx="571" cy="117" r="5"/>
<path class="s-dot" d="M551 132H563L557 139Z"/>
<path class="s-line" d="M526 137L546 140M526 146L546 144M588 137L568 140M588 146L568 144"/>
<path class="s-line" d="M154 115H176" marker-end="url(#n8-h)"/>
<path class="s-line" d="M310 115H332" marker-end="url(#n8-h)"/>
<path class="s-line" d="M466 115H488" marker-end="url(#n8-h)"/>
<text class="t-small" x="24" y="202">only numbers</text>
<text class="t-small" x="180" y="202">lines and curves</text>
<text class="t-small" x="336" y="202">eyes, ears, nose</text>
<text class="t-small" x="492" y="202">a cat's face</text>
<text class="t-mono" x="24" y="240">LIKE THE VISUAL CORTEX: SIMPLE FEATURES FIRST, WHOLE OBJECTS LATER</text>
</svg>
</div>
<figcaption><b>Fig. 08</b> <span>A simplified picture of what the layers of a trained image network respond to. Nobody tells them to look for edges or eyes: these features appear because they help reduce the loss.</span></figcaption>
</figure>

### Where the comparison breaks down

"Learns like a human" is a useful picture, but it's an analogy, not a copy. Aeroplanes were inspired by birds and fly on the same principle of lift, but they don't flap their wings. Neural networks are like that: inspired by the brain, working very differently.

| | Human brain | Artificial neural network |
|---|---|---|
| **Size** | About 86 billion neurons and roughly 100 trillion connections | GPT-3 had 175 billion weights; Example 3 has 8,970 |
| **Energy** | About 20 watts | Training a large model runs thousands of chips for weeks; one study put GPT-3's training at about 1,300 megawatt-hours, roughly a year of electricity for 120 American homes |
| **Examples needed** | A child can learn a new animal from a few pictures | Usually thousands or millions of labelled examples |
| **Signals** | Electrical pulses, where timing matters | Plain numbers, passed once through the layers |
| **How it learns** | Still not fully understood; there's no clear evidence the brain uses backpropagation | Backpropagation and gradient descent, every time |
| **Learning something new** | Keeps old skills while learning new ones | Training on a new task can wipe out the old one, a problem called catastrophic forgetting |
| **When it learns** | All the time, from everyday life | Usually during training only, then its weights are frozen |
| **Understanding** | Common sense, cause and effect, a body in the world | Patterns in its data; it can be confidently wrong in ways no person would be |

### Myths and facts

| Myth | Fact |
|---|---|
| "Neural networks work just like the brain." | They borrow one idea, adjustable connection strengths, and leave out almost everything else. |
| "More layers are always better." | Deeper networks need more data and are harder to train. Example 3 reached 98% with two hidden layers. |
| "The network understands what a 7 is." | It turns pixels into probabilities. Show it an odd 7 and it splits its vote, as in Fig. 05. |
| "Deep learning has replaced classic machine learning." | On tables of data, simpler models often do as well or better, and are cheaper and easier to explain. |
| "Nobody knows how neural networks work." | Every step is simple, well-known maths: Example 2 is about 30 lines. What's hard is explaining *why* millions of learned weights gave a particular answer. |
| "98% accurate means right 98% of the time on anything." | Only on data like its test set. New kinds of data, such as a different handwriting style, can make it much worse. |

---

## Day 4 in one minute

* **Deep learning** is machine learning with neural networks of many layers. "Deep" counts layers.
* Its big advantage: the layers **learn their own features** from raw data, instead of people designing them.
* Each neuron computes a **weighted sum plus a bias**, then an **activation function**. Without activation functions, any number of layers would add up to one straight line.
* The **forward pass** carries numbers from the inputs to the output. **Softmax** turns the final scores into probabilities.
* Training repeats one loop: **forward pass, loss, backward pass (backpropagation), update**, over many **epochs**.
* There are different kinds for different data: **CNNs** for images, **Transformers** for language, and more.
* Artificial neurons borrow one idea from brain cells: **learning means changing connection strengths**.
* A single neuron, the **perceptron**, can only draw one straight line, so it can't learn XOR. Hidden layers and backpropagation fixed that.
* Networks learn a little like people, from examples, practice and feedback, but they need far more data and energy, and they don't understand what they learn.

## Test yourself

Click a question to see the answer.

<details>
<summary>1. What does "deep" mean in deep learning?</summary>
<p>That the network has many hidden layers between its input and its output. It doesn't say anything about how clever the network is.</p>
</details>
<details>
<summary>2. What is the main difference between classic machine learning and deep learning?</summary>
<p>Who finds the features. In classic machine learning, people decide what to measure. In deep learning, the network learns its own features from raw data such as pixels.</p>
</details>
<details>
<summary>3. In the XOR network of Example 1, work out the forward pass for inputs (1, 1).</summary>
<p>Hidden 1: ReLU(1 + 1 + 0) = 2. Hidden 2: ReLU(1 + 1 − 1) = 1. Output: 2 × 1 + 1 × (−2) = 0. So 1 XOR 1 = 0, which is correct.</p>
</details>
<details>
<summary>4. Why does a network need activation functions?</summary>
<p>Without them every layer only multiplies and adds, and any number of such layers adds up to a single multiply-and-add: one straight line. Activation functions bend the line, so a network can learn curved, complicated patterns.</p>
</details>
<details>
<summary>5. Put the four steps of training in order: update, loss, forward pass, backward pass.</summary>
<p>Forward pass, loss, backward pass, update. Then repeat.</p>
</details>
<details>
<summary>6. Why can't a single perceptron learn XOR?</summary>
<p>A single neuron can only separate its inputs with one straight line. XOR's two 1 answers sit on opposite corners, so no single line can put them on one side and the two 0 answers on the other. A hidden layer of two neurons draws two lines and solves it.</p>
</details>
<details>
<summary>7. Name two ways a neural network learns like a person, and two ways it doesn't.</summary>
<p>Like a person: it learns from examples rather than rules, and it improves from feedback on its mistakes. Unlike a person: it needs far more examples, and training it on a new task can make it forget the old one. There are other good answers too, such as energy use, or not understanding what it learned.</p>
</details>

---

**Next: [Day 5: Generative AI](/blog/day-5-generative-ai/).** How AI creates text, images and code, and how generative AI differs from the traditional AI that sorts, scores and predicts.
