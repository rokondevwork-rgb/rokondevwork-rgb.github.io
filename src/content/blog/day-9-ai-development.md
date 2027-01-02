---
title: "Day 9: AI Development — How to Build AI Apps in Python, and the Frameworks and Tools Behind Them"
description: "How AI applications are really built. The parts of an AI app, three ways to get a model, and the steps from idea to running product, with a message sorter trained, saved, put behind a web address and tested in Python. How to call a language model safely, check its answers, control costs and keep secrets safe. Then a tour of the tools: what PyTorch, TensorFlow, Keras, JAX, scikit-learn, Hugging Face, LangChain and LangGraph each do, what has changed recently, and how to choose between them."
pubDate: 2027-01-02T09:00:00+06:00
category: ai-series
tags: ["AI", "AI Development", "Python", "PyTorch", "TensorFlow", "LangChain"]
draft: false
---

This is **Day 9** of the series. [Day 1](/blog/day-1-introduction-to-ai/) introduced AI, [Day 2](/blog/day-2-understanding-ai/) showed how a model learns, [Day 3](/blog/day-3-machine-learning/) covered machine learning, [Day 4](/blog/day-4-deep-learning/) explained neural networks, [Day 5](/blog/day-5-generative-ai/) introduced generative AI, [Day 6](/blog/day-6-large-language-models/) took apart large language models, [Day 7](/blog/day-7-ai-technologies/) covered tokens, embeddings and RAG, and [Day 8](/blog/day-8-ai-agents/) gave the model tools and a goal. Today we put on the builder's helmet:

1. [**How to build AI applications using Python**](#17--how-to-build-ai-applications-using-python) The parts of an AI app, where the model comes from, and the steps from an idea to something people can use, built piece by piece.
2. [**AI frameworks and tools**](#18--ai-frameworks-and-tools-tensorflow-pytorch-langchain-and-more) What TensorFlow, PyTorch, Keras, JAX, scikit-learn, Hugging Face and LangChain are for, how they fit together, and how to choose.

There are five short Python examples that run as they are, and every output shown is real. One uses only Python itself. The others need a few packages, and each example says which. Three more snippets need an account and an API key or a large download, so no output is shown for those. You can skip all the code and still follow the whole day.

---

## 17 · How to Build AI Applications Using Python

Imagine you run a small internet company. Messages arrive all day: "I was charged twice", "the wifi is slow", "I forgot my password". Somebody reads each one and forwards it to the right team. You'd like a program to do the sorting.

That's an AI application, and it's a good one to learn on. It's small, it's useful, and it contains every part that a big one has. We'll build it in this section: train a model, save it, put it behind a web address, connect a language model, and test the result.

### An AI app is mostly ordinary software

People picture an AI app as a giant brain with a thin wrapper round it. It's closer to the opposite. The model is one part, and most of the work goes into the parts around it.

<figure class="fig" style="--cycle: 9s">
<div class="fig-art">
<svg viewBox="0 0 640 284" role="img" aria-labelledby="g9a-t g9a-d">
<title id="g9a-t">The parts of an AI application</title>
<desc id="g9a-d">A person's message enters a screen on the left. It passes to your code in the middle, which has four jobs listed: check the input, prepare it, check the answer, and have a plan B. Your code sends a prepared input to the model on the right and gets a prediction back. Below, your code is connected to two more boxes: your data, and logs and tests. The checked answer returns to the person.</desc>
<defs><marker id="g9a-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="30">SCREEN</text>
<rect class="s-box a-glow" x="24" y="40" width="140" height="124"/>
<text class="t-strong" x="36" y="66">What people see</text>
<text class="t-small" x="36" y="90">a web page,</text>
<text class="t-small" x="36" y="108">a phone app,</text>
<text class="t-small" x="36" y="126">a chat window</text>
<text class="t-mono" x="236" y="30">YOUR CODE</text>
<rect class="s-key a-glow" x="236" y="40" width="180" height="124" style="--at: 1s"/>
<text class="t-strong" x="248" y="66">Most of the work</text>
<text class="t-small" x="248" y="88">check the input</text>
<text class="t-small" x="248" y="106">prepare it for the model</text>
<text class="t-small" x="248" y="124">check the answer</text>
<text class="t-small" x="248" y="142">plan B when it fails</text>
<text class="t-mono" x="488" y="30">MODEL</text>
<rect class="s-box a-glow" x="488" y="40" width="128" height="124" style="--at: 2s"/>
<text class="t-strong" x="500" y="66">The AI part</text>
<text class="t-small" x="500" y="90">yours, open,</text>
<text class="t-small" x="500" y="108">or rented by</text>
<text class="t-small" x="500" y="126">the call</text>
<path class="s-line" d="M164 80H232" marker-end="url(#g9a-h)"/>
<path class="s-line" d="M236 130H168" marker-end="url(#g9a-h)"/>
<path class="s-line" d="M416 80H484" marker-end="url(#g9a-h)"/>
<path class="s-line" d="M488 130H420" marker-end="url(#g9a-h)"/>
<path class="s-flow" pathLength="100" d="M164 80H484"/>
<path class="s-flow s-flow--back" pathLength="100" d="M488 130H168" style="--at: 2.5s"/>
<path class="s-line s-dash" d="M276 164V204"/>
<path class="s-line s-dash" d="M376 164V204"/>
<rect class="s-box" x="140" y="204" width="176" height="52"/>
<text class="t-strong" x="152" y="226">Your data</text>
<text class="t-small" x="152" y="244">orders, documents, users</text>
<rect class="s-box" x="336" y="204" width="186" height="52"/>
<text class="t-strong" x="348" y="226">Logs and tests</text>
<text class="t-small" x="348" y="244">what happened, was it right?</text>
</svg>
</div>
<figcaption><b>Fig. 01</b> <span>The parts of an AI app. The model sits in one box. The code in the middle decides what reaches it, and what is allowed back out to a person.</span></figcaption>
</figure>

Why does the middle box matter so much? Because a model behaves differently from ordinary code:

| | Ordinary code | A model |
|---|---|---|
| Same input, same output? | Always | Not always: a language model may word it differently each time |
| When it's wrong | It usually crashes or shows an error | It gives a wrong answer that looks just like a right one |
| How you fix it | Find the bug, change the line | Better data, a better prompt, or a different model |
| How you test it | It passes or it fails | It's right some percentage of the time |
| Cost per use | Almost nothing | Can be real money for large models |

Good AI apps are built around that table. They assume the model will sometimes be wrong, slow or unavailable, and they still behave sensibly when it is.

### Why Python?

Nearly everything in this series has been in Python, and there are good reasons for it:

* **It's easy to read.** The code looks close to plain English, so beginners can follow it.
* **The libraries are there.** Every tool in Part 18 has Python as its main language.
* **It's fast where it counts.** Python itself is slow, but the heavy arithmetic happens in C++ and GPU code underneath. Python is the steering wheel, not the engine.
* **People know it.** In [Stack Overflow's 2026 survey of developers](https://stackoverflow.blog/2026/10/06/the-results-of-the-2026-developer-survey-are-here/), 58% had used Python, level with SQL and HTML/CSS and just behind JavaScript at 62%.

You can build AI apps in other languages too. JavaScript is common for web apps that call a model over the internet. But if you're learning, Python is where the examples, courses and answers are.

### Three ways to get a model

Before writing any code, decide where the model will come from. There are three choices:

| | Train your own small model | Run an open model | Call a model through an API |
|---|---|---|---|
| What it means | Teach a model on your own examples | Download a ready-trained model and run it yourself | Send text to a company's model and pay per use |
| Good for | Sorting, predicting numbers, spotting odd cases | Private data, high volume, working offline | Writing, summarising, answering questions, agents |
| You need | Labelled examples | A capable computer, often with a GPU | An account, a key and a budget |
| Cost | Very low to run | The computer and its electricity | Grows with every call |
| Your data goes | Nowhere | Nowhere | To the provider |
| Everyday analogy | Growing your own vegetables | Buying ingredients and cooking | Eating at a restaurant |

Beginners often reach straight for the third one. It's the quickest way to a demo, but not always the best tool. Sorting messages into three teams is a classic [supervised learning](/blog/day-3-machine-learning/#supervised-learning-learning-with-an-answer-key) job: a small model trained in a second can do it on any laptop, for free, with nothing leaving the building. That's where we'll start.

### The steps, from idea to running app

| Step | The question it answers | For our message sorter |
|---|---|---|
| 1. Define the job | What goes in, what comes out, and what counts as good? | A message in, a team name out; at least 9 in 10 right |
| 2. Collect examples | What does real input look like? | Past messages, each marked with the right team |
| 3. Build the simplest version | Can something basic do it? | A small text classifier |
| 4. Test on unseen cases | Is it good enough? | Messages kept aside from training |
| 5. Wrap it | How will other programs use it? | A web address that accepts a message |
| 6. Ship it | Can people rely on it? | Run it on a server, with limits and logs |
| 7. Watch and improve | Is it still good? | Read its mistakes, add examples, repeat |

Step 1 is the one people skip, and the one that sinks projects. "Use AI to improve support" isn't a job you can build or test. "Send each message to the right one of three teams" is.

### Setting up

Two habits will save you hours. First, give each project its own **virtual environment**, a private folder of packages, so that one project's upgrades can't break another. Second, never write a password or API key inside your code.

```bash
python -m venv .venv                 # make a private environment for this project
source .venv/bin/activate            # switch it on (Windows: .venv\Scripts\activate)
pip install scikit-learn joblib fastapi httpx2
pip freeze > requirements.txt        # write down the exact versions you used
```

That last line matters more in AI than elsewhere, because the libraries change quickly. Example 1 below is a small case in point: the setting it uses, `alpha`, arrived in scikit-learn 1.10 in December 2026, replacing an older one called `C`. On an older version, write `C=10` instead of `alpha=0.1`; the result is the same.

### Example 1: train a model and save it

This trains the message sorter on 24 examples and tries it on eight messages it has never seen. **TF-IDF**, which we met in [Day 7](/blog/day-7-ai-technologies/#example-3-a-mini-rag-pipeline), turns each message into numbers, and logistic regression learns which numbers go with which team.

```python
# train.py: learn to sort support messages, then save the result to a file
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

EXAMPLES = {
    "billing": ["I was charged twice this month", "my bill is higher than last month", "please refund my payment",
                "I paid but the invoice still says due", "why is there an extra charge on my bill",
                "send me the invoice for June", "the payment failed but money was taken", "I want a refund for last month"],
    "internet": ["the internet is not working", "my connection is very slow tonight", "the router has a red light",
                 "wifi keeps disconnecting every few minutes", "no connection since this morning",
                 "pages load slowly and videos stop", "the router will not turn on", "internet speed is slow in the evening"],
    "account": ["I forgot my password", "how do I change my email address", "I cannot log in to my account",
                "please update my phone number", "my account is locked", "reset my password please",
                "change the name on my account", "the login code never arrives"],
}
texts = [t for group in EXAMPLES.values() for t in group]
labels = [name for name, group in EXAMPLES.items() for _ in group]

model = make_pipeline(TfidfVectorizer(ngram_range=(1, 2)), LogisticRegression(alpha=0.1))
model.fit(texts, labels)

# Messages the model has never seen, each with the right answer
TEST = [("there is an extra charge on my invoice", "billing"), ("I need a refund, you charged me twice", "billing"),
        ("my wifi is slow again", "internet"), ("the router light is red and nothing loads", "internet"),
        ("I can't log in, it says my password is wrong", "account"), ("I want to change my phone number", "account"),
        ("do you have a shop in Sylhet", "?"), ("thank you, have a nice day", "?")]

for text, truth in TEST:
    chances = dict(zip(model.classes_, model.predict_proba([text])[0]))
    best = max(chances, key=chances.get)
    print(f"{best:<9} {chances[best]:4.0%}   right answer: {truth:<9} {text}")

joblib.dump(model, "router.joblib")
print("saved router.joblib")
```

```text
billing    73%   right answer: billing   there is an extra charge on my invoice
billing    75%   right answer: billing   I need a refund, you charged me twice
internet   64%   right answer: internet  my wifi is slow again
internet   83%   right answer: internet  the router light is red and nothing loads
account    73%   right answer: account   I can't log in, it says my password is wrong
account    80%   right answer: account   I want to change my phone number
account    46%   right answer: ?         do you have a shop in Sylhet
internet   37%   right answer: ?         thank you, have a nice day
saved router.joblib
```

All six real requests went to the right team. Now look at the last two. Nobody trained the model on shop locations or thank-you notes, and it has no way to say "none of these". It still has to pick something, so it picks badly: "do you have a shop in Sylhet" goes to *account*. That isn't a bug. It's how classifiers work, and it's why the number beside each answer is so useful.

<figure class="fig" style="--cycle: 9s">
<div class="fig-art">
<svg viewBox="0 0 640 296" role="img" aria-labelledby="g9b-t g9b-d">
<title id="g9b-t">How sure the model was about each test message</title>
<desc id="g9b-d">Eight horizontal bars show the confidence from Example 1's real output. Extra charge on invoice, 73 percent. Refund, charged twice, 75 percent. Wifi slow again, 64 percent. Router light red, 83 percent. Can't log in, 73 percent. Change phone number, 80 percent. Then two messages that fit no team: shop in Sylhet, 46 percent, and thank you, 37 percent. A vertical dashed line at 60 percent separates the first six from the last two.</desc>
<text class="t-mono" x="24" y="28">EXAMPLE 1 · HOW SURE THE MODEL WAS</text>
<text class="t-small t-end" x="196" y="58">extra charge on invoice</text>
<rect class="s-fill a-grow" x="206" y="46" width="248" height="16"/>
<text class="t-small" x="462" y="58">73% · billing</text>
<text class="t-small t-end" x="196" y="84">refund, charged twice</text>
<rect class="s-fill a-grow" x="206" y="72" width="255" height="16" style="--at: 0.2s"/>
<text class="t-small" x="469" y="84">75% · billing</text>
<text class="t-small t-end" x="196" y="110">wifi is slow again</text>
<rect class="s-fill a-grow" x="206" y="98" width="218" height="16" style="--at: 0.4s"/>
<text class="t-small" x="432" y="110">64% · internet</text>
<text class="t-small t-end" x="196" y="136">router light is red</text>
<rect class="s-fill a-grow" x="206" y="124" width="282" height="16" style="--at: 0.6s"/>
<text class="t-small" x="496" y="136">83% · internet</text>
<text class="t-small t-end" x="196" y="162">can't log in</text>
<rect class="s-fill a-grow" x="206" y="150" width="248" height="16" style="--at: 0.8s"/>
<text class="t-small" x="462" y="162">73% · account</text>
<text class="t-small t-end" x="196" y="188">change my phone number</text>
<rect class="s-fill a-grow" x="206" y="176" width="272" height="16" style="--at: 1s"/>
<text class="t-small" x="486" y="188">80% · account</text>
<text class="t-small t-end" x="196" y="214">shop in Sylhet?</text>
<rect class="s-fill--key a-grow" x="206" y="202" width="156" height="16" style="--at: 1.2s"/>
<text class="t-small" x="424" y="214">46% · fits no team</text>
<text class="t-small t-end" x="196" y="240">thank you, nice day</text>
<rect class="s-fill--key a-grow" x="206" y="228" width="126" height="16" style="--at: 1.4s"/>
<text class="t-small" x="424" y="240">37% · fits no team</text>
<path class="s-line s-dash" d="M410 40V254"/>
<text class="t-small t-mid" x="410" y="274">60%: below this line, ask a person</text>
</svg>
</div>
<figcaption><b>Fig. 02</b> <span>The real confidence scores from Example 1. Both messages that belong to no team fall below 60%, so a simple cut-off catches them.</span></figcaption>
</figure>

A cut-off at 60% would keep all six good answers and hand both strays to a person. With only eight messages that's a lucky neat picture, not proof. In a real project you'd choose the line using hundreds of messages, and expect some good answers to fall below it and some bad ones to sneak above.

The final line saves the trained model to a file, `router.joblib`. Training happened once. From here on, the app just loads the file.

One safety note: a saved model like this can contain code that runs when it's loaded. **Only load model files you made yourself or got from someone you trust.**

### Example 2: put the model behind a web address

A file on your laptop helps nobody else. To let a website, a phone app or another program use the model, you wrap it in an **API**: a web address that takes a request and returns an answer. **FastAPI** is a popular Python library for this.

```python
# app.py: put the saved model behind a web address
import joblib
from fastapi import FastAPI
from pydantic import BaseModel, Field

app = FastAPI(title="Message sorter")
model = joblib.load("router.joblib")          # loaded once, when the app starts
SURE_ENOUGH = 0.60                            # below this, a person decides

class Message(BaseModel):                     # what a request must look like
    text: str = Field(min_length=3, max_length=500)

class Answer(BaseModel):                      # what we promise to send back
    team: str
    confidence: float

@app.post("/sort")
def sort_message(message: Message) -> Answer:
    chances = model.predict_proba([message.text])[0]
    best = chances.argmax()
    team = model.classes_[best] if chances[best] >= SURE_ENOUGH else "a person"
    return Answer(team=team, confidence=round(float(chances[best]), 2))

# Try it without starting a server: TestClient sends the app pretend web requests
if __name__ == "__main__":
    from fastapi.testclient import TestClient
    client = TestClient(app)
    for body in [{"text": "the router light is red and nothing loads"},
                 {"text": "do you have a shop in Sylhet"},
                 {"text": "hi"},
                 {"message": "my wifi is slow"}]:
        reply = client.post("/sort", json=body)
        data = reply.json()
        if reply.status_code == 200:
            print(reply.status_code, data)
        else:
            print(reply.status_code, "rejected:", data["detail"][0]["loc"][-1], "-", data["detail"][0]["msg"])
```

```text
200 {'team': 'internet', 'confidence': 0.83}
200 {'team': 'a person', 'confidence': 0.46}
422 rejected: text - String should have at least 3 characters
422 rejected: text - Field required
```

Read the four results as four different situations:

| Request | What happened | Which part handled it |
|---|---|---|
| A clear message | Sorted to *internet*, 83% sure | The model |
| A message that fits no team | Sent to a person, because 46% is under the line | Your rule |
| "hi" | Refused: too short to sort | The `Message` description |
| The wrong field name | Refused: `text` is missing | The `Message` description |

Only the first row is the model at work. The other three are ordinary code, protecting the model from bad input and the user from bad guesses.

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 262" role="img" aria-labelledby="g9c-t g9c-d">
<title id="g9c-t">The path of one request through Example 2</title>
<desc id="g9c-d">A request enters from the left and meets three stages in a row. First, a check: is the input valid? If not, an arrow goes down to a box marked refused, code 422. Second, the model gives a team and a confidence. Third, a check: at least 60 percent sure? If not, an arrow goes down to a box marked a person decides. If yes, an arrow goes right to a box marked team name, code 200.</desc>
<defs><marker id="g9c-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-small" x="20" y="74">request</text>
<path class="s-line" d="M20 84H76" marker-end="url(#g9c-h)"/>
<rect class="s-key a-glow" x="80" y="50" width="124" height="68"/>
<text class="t-strong" x="92" y="76">Valid input?</text>
<text class="t-small" x="92" y="98">3 to 500 letters</text>
<path class="s-line" d="M204 84H244" marker-end="url(#g9c-h)"/>
<text class="t-small" x="212" y="76">yes</text>
<rect class="s-box a-glow" x="248" y="50" width="112" height="68" style="--at: 1.5s"/>
<text class="t-strong" x="260" y="76">Model</text>
<text class="t-small" x="260" y="98">team + how sure</text>
<path class="s-line" d="M360 84H396" marker-end="url(#g9c-h)"/>
<rect class="s-key a-glow" x="400" y="50" width="106" height="68" style="--at: 3s"/>
<text class="t-strong" x="412" y="76">60% sure?</text>
<text class="t-small" x="412" y="98">your rule</text>
<path class="s-line" d="M506 84H540" marker-end="url(#g9c-h)"/>
<text class="t-small" x="512" y="76">yes</text>
<rect class="s-out a-glow" x="544" y="50" width="76" height="68" style="--at: 4s"/>
<text class="t-strong" x="554" y="76">Team</text>
<text class="t-small" x="554" y="98">code 200</text>
<path class="s-line" d="M142 118V176" marker-end="url(#g9c-h)"/>
<text class="t-small" x="150" y="150">no</text>
<rect class="s-box" x="80" y="180" width="150" height="52"/>
<text class="t-strong" x="92" y="202">Refused</text>
<text class="t-small" x="92" y="220">code 422, says why</text>
<path class="s-line" d="M453 118V176" marker-end="url(#g9c-h)"/>
<text class="t-small" x="461" y="150">no</text>
<rect class="s-box" x="378" y="180" width="150" height="52"/>
<text class="t-strong" x="390" y="202">A person decides</text>
<text class="t-small" x="390" y="220">code 200</text>
<path class="s-flow" pathLength="100" d="M20 84H544"/>
</svg>
</div>
<figcaption><b>Fig. 03</b> <span>One request, three stages. The two highlighted checks are plain code written by you. They decide what the model sees and whether its answer is used.</span></figcaption>
</figure>

To run it for real, install a server with `pip install "fastapi[standard]"` and type `fastapi dev app.py`. FastAPI also builds a web page at `/docs` where you can try the address by hand.

### Calling a large language model

Our small model can sort messages, but it can't write a reply. For that you'd call a large language model. This snippet drafts an answer to a customer. **It needs an Anthropic account and an API key, and each call costs a little, so no output is shown.**

```python
# Needs an API key: pip install anthropic, then set the ANTHROPIC_API_KEY environment variable.
import anthropic

client = anthropic.Anthropic(timeout=30, max_retries=3)   # don't wait forever; retry if busy

def draft_reply(message, team, facts):
    reply = client.messages.create(
        model="claude-haiku-5-5",              # model names change often: check the provider's list
        max_tokens=300,                        # a ceiling on length, and so on cost
        system="You draft short, polite replies for a small internet company. "
               "Use only the facts given. If they don't answer the question, say a person will follow up.",
        messages=[{"role": "user",
                   "content": f"Team: {team}\nFacts:\n{facts}\n\nCustomer message:\n{message}"}],
    )
    return reply.content[0].text

print(draft_reply("I was charged twice this month", "billing",
                  "- Double charges are refunded within 5 working days."))
```

Notice what the code does besides asking:

* **The key isn't in the code.** The library reads it from an environment variable on your computer.
* **The system prompt sets the rules**, and the facts come from you. That's [RAG](/blog/day-7-ai-technologies/#14--what-is-rag-retrieval-augmented-generation-and-how-does-it-work) in miniature: give the model the truth instead of hoping it remembers.
* **There are limits** on waiting time and on length.
* **It drafts, it doesn't send.** A person can read the reply first.

Every provider's library looks much like this. OpenAI, Google and others differ in the names, not in the idea.

### Example 3: the wrapper every LLM app needs

Language models fail in ways ordinary code doesn't. The service is overloaded. The reply comes back as a chatty sentence when you asked for data. Or the data is well formed and still wrong, naming a team that doesn't exist. This example wraps a model call so that none of those reach the user. A scripted stand-in plays the model, so the run is the same every time and needs no key. It uses only Python itself.

```python
# The wrapper: everything between your app and an unreliable model
import json, time

class Busy(Exception):
    """The provider is overloaded. Worth trying again."""

# A stand-in for a real model API. It plays back a script, so the run is the same every time.
SCRIPT = [Busy("overloaded"),
          "Sure! The team is billing.",                          # not JSON
          '{"team": "finance", "urgent": true}',                 # JSON, but no such team
          '{"team": "billing", "urgent": true}']                 # correct
calls = 0
def fake_model(prompt):
    global calls
    reply = SCRIPT[min(calls, len(SCRIPT) - 1)]
    calls += 1
    if isinstance(reply, Exception):
        raise reply
    return reply

TEAMS = {"billing", "internet", "account"}
def check(raw):
    """Turn the model's text into data we can trust, or say exactly what is wrong."""
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        raise ValueError("reply was not JSON")
    if data.get("team") not in TEAMS:
        raise ValueError(f"unknown team {data.get('team')!r}")
    if not isinstance(data.get("urgent"), bool):
        raise ValueError("urgent must be true or false")
    return data

cache = {}
def ask(message, tries=5, wait=0.1):
    if message in cache:
        print("  from the cache, no model call")
        return cache[message]
    prompt = f'Reply only with JSON like {{"team": "...", "urgent": true}}. Teams: {sorted(TEAMS)}. Message: {message}'
    for attempt in range(1, tries + 1):
        try:
            cache[message] = check(fake_model(prompt))
            print(f"  try {attempt}: good answer")
            return cache[message]
        except Busy as problem:
            print(f"  try {attempt}: {problem}, waiting {wait:.1f}s")
            time.sleep(wait)
            wait *= 2                                            # wait longer each time
        except ValueError as problem:
            print(f"  try {attempt}: {problem}, asking again")
            prompt += f"\nYour last reply was rejected: {problem}."
    return {"team": "a person", "urgent": False}                 # never leave the user with a crash

question = "You charged me twice and I need the money back today!"
for _ in range(2):
    print("asking...")
    print(" ", ask(question))
print("model calls:", calls)
```

```text
asking...
  try 1: overloaded, waiting 0.1s
  try 2: reply was not JSON, asking again
  try 3: unknown team 'finance', asking again
  try 4: good answer
  {'team': 'billing', 'urgent': True}
asking...
  from the cache, no model call
  {'team': 'billing', 'urgent': True}
model calls: 4
```

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 232" role="img" aria-labelledby="g9d-t g9d-d">
<title id="g9d-t">What happened on each try in Example 3</title>
<desc id="g9d-d">Five boxes in a row. Try 1: the service was busy, so the wrapper waited. Try 2: the reply was a sentence, not JSON, so it asked again. Try 3: the reply was JSON but named a team that does not exist, finance, so it asked again. Try 4: a good answer, billing and urgent. The fifth box is the same question asked a second time: answered from the cache with no model call.</desc>
<defs><marker id="g9d-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="20" y="28">FIRST TIME: FOUR CALLS</text>
<rect class="s-box a-glow" x="20" y="42" width="102" height="92"/>
<text class="t-mono" x="30" y="62">TRY 1</text>
<text class="t-strong" x="30" y="86">busy</text>
<text class="t-small" x="30" y="108">wait, then</text>
<text class="t-small" x="30" y="124">try again</text>
<path class="s-line" d="M122 88H138" marker-end="url(#g9d-h)"/>
<rect class="s-box a-glow" x="142" y="42" width="102" height="92" style="--at: 1s"/>
<text class="t-mono" x="152" y="62">TRY 2</text>
<text class="t-strong" x="152" y="86">not JSON</text>
<text class="t-small" x="152" y="108">say what was</text>
<text class="t-small" x="152" y="124">wrong, ask</text>
<path class="s-line" d="M244 88H260" marker-end="url(#g9d-h)"/>
<rect class="s-box a-glow" x="264" y="42" width="102" height="92" style="--at: 2s"/>
<text class="t-mono" x="274" y="62">TRY 3</text>
<text class="t-strong" x="274" y="86">"finance"</text>
<text class="t-small" x="274" y="108">no such team,</text>
<text class="t-small" x="274" y="124">ask again</text>
<path class="s-line" d="M366 88H382" marker-end="url(#g9d-h)"/>
<rect class="s-out a-glow" x="386" y="42" width="102" height="92" style="--at: 3s"/>
<text class="t-mono" x="396" y="62">TRY 4</text>
<text class="t-strong" x="396" y="86">billing</text>
<text class="t-small" x="396" y="108">passes every</text>
<text class="t-small" x="396" y="124">check</text>
<text class="t-mono" x="514" y="28">SECOND TIME</text>
<rect class="s-key a-glow" x="514" y="42" width="106" height="92" style="--at: 4.5s"/>
<text class="t-mono" x="524" y="62">NO CALL</text>
<text class="t-strong" x="524" y="86">cache</text>
<text class="t-small" x="524" y="108">same answer,</text>
<text class="t-small" x="524" y="124">free, instant</text>
<path class="s-line s-dash" d="M437 134V160H567V138" marker-end="url(#g9d-h)"/>
<text class="t-small t-mid" x="502" y="178">saved for next time</text>
<path class="s-flow" pathLength="100" d="M20 144H488"/>
<text class="t-small" x="20" y="210">If all five tries had failed, the message would have gone to a person, not to an error page.</text>
</svg>
</div>
<figcaption><b>Fig. 04</b> <span>Example 3's real run. Three different failures, three different responses, and the user sees none of them.</span></figcaption>
</figure>

Four ideas are doing the work, and you'll meet them in every serious AI app:

| Idea | What it does | Why it matters |
|---|---|---|
| **Retry, waiting longer each time** | Handles a busy or briefly broken service | Hammering an overloaded service makes things worse |
| **Check the answer's shape and values** | Turns loose text into data you can trust | "finance" looked perfect and was wrong |
| **Cache** | Remembers answers to repeated questions | Saves money and time |
| **Fall back** | Sends the message to a person if all else fails | The user always gets somewhere |

Most providers now offer **structured outputs**, where you give a description of the data you want and the model's reply is made to fit it. That removes most of try 2's trouble. It doesn't remove try 3's, unless you also list the allowed teams, and no format can promise that *billing* was the right choice. Keep the checks.

### Testing an AI app

With ordinary code you write a test, and it passes or fails. With a model, you need to ask how often it's right. So you build an **evaluation set**, usually just called **evals**: a list of realistic inputs, each with the answer you'd accept. Then, every time you change something, you run the whole list again.

| | Ordinary test | Eval |
|---|---|---|
| Asks | Does this function return 4? | How many of these 200 messages are sorted correctly? |
| Result | Pass or fail | A score, such as 93% |
| You compare with | The right answer | The right answer, and last week's score |
| Run it when | The code changes | The code, the prompt, the model or the data changes |

For answers in free text there's rarely one right wording. You can check for facts that must appear, have people rate a sample, or ask a second model to grade against clear written rules. That last one is fast but makes mistakes of its own, so compare it with human ratings before you rely on it.

Start small. Thirty well-chosen examples will teach you more than no examples and a good feeling. And when the app gets something wrong in real life, add that case to the list. It can never surprise you twice.

### Shipping it, and keeping it running

| Question | A sensible first answer |
|---|---|
| How will people use it? | For a quick demo, **Streamlit** or **Gradio** builds a web page from a short Python script. For a product, a normal website that calls your API |
| Where will it run? | A small cloud server is enough when the model is small or lives behind someone else's API. Your own large model needs a machine with a GPU |
| How do I pack it up? | A **container** (Docker is the best-known tool) bundles your code, its packages and its settings, so it runs the same everywhere |
| What will it cost? | For LLM calls, multiply: calls per day × [tokens](/blog/day-7-ai-technologies/#tokens-a-quick-recap-and-why-they-matter-in-practice) per call × the price per token. Do this sum before launch, and set a spending limit |
| How do I know it's working? | Log each request's time, cost, confidence and result. Watch how often it falls back to a person |
| Will it stay good? | Not by itself. Customers start asking about new things, and a model trained on last year's messages slowly slips. Test it regularly on fresh examples |

### Security and privacy, before you launch

AI apps have all the usual security problems and some new ones. The security organisation OWASP keeps a list of the [top ten risks for apps built on language models](https://genai.owasp.org/resource/owasp-genai-llm-top-10-2026/). In the 2026 edition the first three are **prompt injection** (hidden instructions in the text a model reads), **leaking sensitive information**, and **excessive agency**, which means giving the AI more power than the job needs. [Day 8](/blog/day-8-ai-agents/#what-can-go-wrong-when-ai-can-act) looked at the first and the last of those in detail.

A short checklist covers most of it:

* **Keep keys out of your code.** Use environment variables or a secrets manager. If a key is ever uploaded to a public place, cancel it at once; deleting the file isn't enough.
* **Treat the model's output like a stranger's input.** Never paste it straight into a database command, a web page or a terminal.
* **Send the model only what it needs.** If it doesn't need a customer's name or phone number, leave them out.
* **Know where the data goes.** Read the provider's policy on storing and training on your data, and the privacy rules that apply to your users.
* **Limit everything**: requests per user, length of input, money per day.
* **Say it's AI.** People should know when they're talking to a machine, and how to reach a person.

### Common beginner mistakes

| Mistake | What to do instead |
|---|---|
| Starting with the tool: "let's use an agent" | Start with the job, then pick the simplest tool that does it |
| Testing on the examples the model learned from | Keep a separate set aside, as [Day 3](/blog/day-3-machine-learning/#how-do-you-know-it-learned) explained |
| Judging by three good demos | Write down 30 or more test cases and count |
| Trusting a reply because it looks neat | Check its shape and its values in code |
| Changing the prompt, the model and the data all at once | Change one thing, run the evals, then change the next |
| No plan for when the model is down | Decide the fallback on day one |

### Key words from Part 17

| Word | Meaning |
|---|---|
| **API** | An agreed way for one program to ask another for something, often over the web |
| **API key** | A secret that identifies and bills your account |
| **Virtual environment** | A private set of packages for one project |
| **Inference** | Using a trained model to get an answer, as opposed to training it |
| **Eval** | A test set and score for an AI app |
| **Fallback** | What the app does when the model fails |
| **Cache** | Saved answers, reused for repeated questions |
| **Deployment** | Putting the app where others can use it |

---

## 18 · AI Frameworks and Tools: TensorFlow, PyTorch, LangChain, and More

You could write everything in this series by hand. We did, in places: [Day 4](/blog/day-4-deep-learning/) built a neural network from scratch and [Day 8](/blog/day-8-ai-agents/#example-1-an-agent-loop-in-50-lines) built an agent loop. Nobody does that for a real product, for the same reason nobody forges their own nails to build a house. **Frameworks** are the ready-made parts.

The trouble is that there are so many of them, and their names appear side by side in job adverts as if they were rivals. "TensorFlow, PyTorch, LangChain" sounds like "Pepsi, Coke, Fanta". It's really more like "engine, gearbox, satnav": they do different jobs, and a project may use several at once.

### The map

<figure class="fig" style="--cycle: 10s">
<div class="fig-art">
<svg viewBox="0 0 640 330" role="img" aria-labelledby="g9e-t g9e-d">
<title id="g9e-t">The layers of AI tools, from your app down to the chips</title>
<desc id="g9e-d">Five layers stacked from top to bottom. Layer 5, your app: FastAPI, Streamlit, Gradio. Layer 4, LLM apps and agents: LangChain, LangGraph, LlamaIndex. Layer 3, ready-trained models: Hugging Face Transformers, Ollama, vLLM, or a provider's API. Layer 2, building and training models: PyTorch, Keras, JAX, TensorFlow, and scikit-learn for smaller models. Layer 1, the hardware: ordinary processors, GPUs and TPUs. Each layer rests on the one below.</desc>
<text class="t-mono" x="24" y="28">EACH LAYER RESTS ON THE ONE BELOW</text>
<rect class="s-out a-glow" x="24" y="42" width="592" height="46" style="--at: 4s"/>
<text class="t-strong" x="38" y="70">Your app</text>
<text class="t-small" x="250" y="70">FastAPI · Streamlit · Gradio</text>
<rect class="s-box a-glow" x="24" y="96" width="592" height="46" style="--at: 3s"/>
<text class="t-strong" x="38" y="124">LLM apps and agents</text>
<text class="t-small" x="250" y="124">LangChain · LangGraph · LlamaIndex</text>
<rect class="s-box a-glow" x="24" y="150" width="592" height="46" style="--at: 2s"/>
<text class="t-strong" x="38" y="178">Ready-trained models</text>
<text class="t-small" x="250" y="178">Hugging Face · Ollama · vLLM · a provider's API</text>
<rect class="s-key a-glow" x="24" y="204" width="592" height="46" style="--at: 1s"/>
<text class="t-strong" x="38" y="232">Building and training</text>
<text class="t-small" x="250" y="232">PyTorch · Keras · JAX · TensorFlow · scikit-learn</text>
<rect class="s-box a-glow" x="24" y="258" width="592" height="46"/>
<text class="t-strong" x="38" y="286">Hardware</text>
<text class="t-small" x="250" y="286">ordinary processors · GPUs · TPUs</text>
<path class="s-flow" pathLength="100" d="M600 300V46"/>
</svg>
</div>
<figcaption><b>Fig. 05</b> <span>Where the famous names live. PyTorch and LangChain are two floors apart, so "PyTorch or LangChain?" is the wrong question. "PyTorch or JAX?" is a real one.</span></figcaption>
</figure>

Most people only ever work on the top floors. If you call a model through an API, the provider handles everything below. You need the "building and training" floor when you make or adapt models yourself.

### What a deep learning framework does for you

Training a neural network means working out, for every knob, which way to turn it. [Day 4](/blog/day-4-deep-learning/#how-a-network-trains-itself) called this backpropagation. By hand, every new layer means working out new equations. A deep learning framework does three big things for you:

1. **Automatic gradients** (*autograd*). You write how the network makes its prediction. The framework works out every gradient.
2. **Speed.** The same code runs on a GPU, often many times faster, without rewriting the maths.
3. **Ready-made parts.** Layers, training methods, and tools for loading data and saving models.

### Example 4: by hand, then with PyTorch

This computes the same gradients twice, for the XOR puzzle from Day 4: first with NumPy and equations we worked out ourselves, then by asking PyTorch. It needs `pip install numpy torch`.

```python
import numpy as np
import torch

# XOR: the answer is 1 when exactly one input is 1
X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=np.float32)
y = np.array([[0], [1], [1], [0]], dtype=np.float32)
rng = np.random.default_rng(3)
W1, b1 = rng.normal(size=(2, 8)).astype(np.float32), np.zeros((1, 8), dtype=np.float32)
W2, b2 = rng.normal(size=(8, 1)).astype(np.float32), np.zeros((1, 1), dtype=np.float32)

# --- By hand: we work out every gradient ourselves ---
def numpy_gradients():
    h = np.tanh(X @ W1 + b1)                       # forward: hidden layer
    p = 1 / (1 + np.exp(-(h @ W2 + b2)))           # forward: output, 0 to 1
    d2 = (p - y) / len(X)                          # backward: error at the output
    d1 = (d2 @ W2.T) * (1 - h ** 2)                # backward: error at the hidden layer
    return X.T @ d1, d1.sum(0, keepdims=True), h.T @ d2, d2.sum(0, keepdims=True)

# --- With PyTorch: write the forward pass, and ask for the gradients ---
net = torch.nn.Sequential(torch.nn.Linear(2, 8), torch.nn.Tanh(), torch.nn.Linear(8, 1))
with torch.no_grad():                              # start from the same weights as above
    net[0].weight.copy_(torch.from_numpy(W1.T)); net[0].bias.copy_(torch.from_numpy(b1[0]))
    net[2].weight.copy_(torch.from_numpy(W2.T)); net[2].bias.copy_(torch.from_numpy(b2[0]))
loss_fn = torch.nn.BCEWithLogitsLoss()
Xt, yt = torch.from_numpy(X), torch.from_numpy(y)

loss = loss_fn(net(Xt), yt)
loss.backward()                                    # one line replaces the two "backward" lines
biggest_gap = np.abs(numpy_gradients()[0] - net[0].weight.grad.numpy().T).max()
print(f"largest difference between the two sets of gradients: {biggest_gap:.0e}")

# --- Train the PyTorch version ---
optimizer = torch.optim.Adam(net.parameters(), lr=0.05)
for step in range(201):
    optimizer.zero_grad()
    loss = loss_fn(net(Xt), yt)
    loss.backward()
    optimizer.step()
    if step % 50 == 0:
        print(f"step {step:3}  loss {loss.item():.4f}")
answers = torch.sigmoid(net(Xt)).detach().numpy().ravel()
for pair, answer in zip(X.astype(int).tolist(), answers):
    print(pair, "->", f"{answer:.2f}")
```

```text
largest difference between the two sets of gradients: 1e-08
step   0  loss 0.8362
step  50  loss 0.0384
step 100  loss 0.0048
step 150  loss 0.0025
step 200  loss 0.0016
[0, 0] -> 0.00
[0, 1] -> 1.00
[1, 0] -> 1.00
[1, 1] -> 0.00
```

The largest difference between the two sets of gradients is about 0.00000001, which is just rounding. So PyTorch isn't doing anything magical. It does the same sums, without you having to work them out. For this tiny network we had to write two "backward" lines. For a network with a hundred layers you'd have to write hundreds; with PyTorch it's still one call, `loss.backward()`.

<figure class="fig" style="--cycle: 8s">
<div class="fig-art">
<svg viewBox="0 0 640 250" role="img" aria-labelledby="g9f-t g9f-d">
<title id="g9f-t">What you write, and what the framework works out</title>
<desc id="g9f-d">A row of four boxes connected left to right shows the forward pass: input, hidden layer, output, loss. This row is marked you write this. Below, arrows run right to left from the loss back to the output and the hidden layer, carrying gradients. This row is marked the framework works this out. A box at the bottom left says: then the optimizer turns every knob a little, and the cycle repeats.</desc>
<defs><marker id="g9f-h" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path class="s-head" d="M0 0L10 5L0 10z"/></marker></defs>
<text class="t-mono" x="24" y="28">FORWARD: YOU WRITE THIS</text>
<rect class="s-box a-glow" x="24" y="42" width="110" height="52"/>
<text class="t-strong t-mid" x="79" y="73">input</text>
<path class="s-line" d="M134 68H180" marker-end="url(#g9f-h)"/>
<rect class="s-key a-glow" x="184" y="42" width="120" height="52" style="--at: 0.6s"/>
<text class="t-strong t-mid" x="244" y="73">hidden layer</text>
<path class="s-line" d="M304 68H350" marker-end="url(#g9f-h)"/>
<rect class="s-key a-glow" x="354" y="42" width="110" height="52" style="--at: 1.2s"/>
<text class="t-strong t-mid" x="409" y="73">output</text>
<path class="s-line" d="M464 68H510" marker-end="url(#g9f-h)"/>
<rect class="s-out a-glow" x="514" y="42" width="102" height="52" style="--at: 1.8s"/>
<text class="t-strong t-mid" x="565" y="66">loss</text>
<text class="t-small t-mid" x="565" y="84">how wrong?</text>
<path class="s-line s-dash" d="M565 94V140H413V98" marker-end="url(#g9f-h)"/>
<path class="s-line s-dash" d="M405 98V140H244V98" marker-end="url(#g9f-h)"/>
<text class="t-small t-mid" x="489" y="132">gradients</text>
<text class="t-small t-mid" x="324" y="132">gradients</text>
<text class="t-mono" x="244" y="166">BACKWARD: THE FRAMEWORK WORKS THIS OUT</text>
<path class="s-flow" pathLength="100" d="M24 68H565"/>
<path class="s-flow s-flow--back" pathLength="100" d="M565 94V140H244" style="--at: 2.5s"/>
<rect class="s-box" x="24" y="190" width="592" height="40"/>
<text class="t-small" x="38" y="215"><tspan class="t-strong">Then the optimizer</tspan> turns every knob a little, and the whole thing repeats: 201 times in Example 4.</text>
</svg>
</div>
<figcaption><b>Fig. 06</b> <span>The bargain at the heart of every deep learning framework. You describe the forward pass, and the backward pass comes free.</span></figcaption>
</figure>

### PyTorch

**PyTorch** grew out of Facebook's AI research lab and became public in early 2017. Since 2022 it has belonged to the **PyTorch Foundation**, part of the non-profit Linux Foundation, rather than to one company. Version 2.16 came out in December 2026, and new versions now arrive about every two months.

Its big attraction was that it feels like ordinary Python. You can stop in the middle of a network, print a value, use a normal `if`, and find mistakes the normal way. Researchers loved that, so new ideas tended to appear in PyTorch first, and the tools followed the ideas.

**Choose it when** you're learning deep learning seriously, adapting open models, or following research. For most newcomers it's the default choice today.

### TensorFlow: a giant that stopped growing

**TensorFlow** came from Google in November 2015, and for years it was the most famous name in the field. It was built for big, serious systems: train once, then run on servers, in browsers and on phones.

If you read one section of this tour twice, make it this one, because a lot of older advice is now out of date. In March 2026 [Google said](https://developers.googleblog.com/whats-new-in-tensorflow-221/) that work on TensorFlow would focus only on security and bug fixes, keeping up with its dependencies, and reviewing critical fixes from the community. It repeated this with [version 2.22 in December](https://developers.googleblog.com/whats-new-in-tensorflow-222/), and for new generative AI work it points people to Keras 3, JAX and TorchTPU, a way to run PyTorch on Google's own chips.

| What it means | What it doesn't mean |
|---|---|
| Don't expect big new features | It hasn't been switched off or abandoned |
| For a new project, look elsewhere first | Existing systems don't need to be rewritten in a panic |
| Its phone version, TensorFlow Lite, now lives on as a separate project called **LiteRT** | Your TensorFlow skills aren't wasted: the ideas are the same everywhere |

**Choose it when** you're joining a team that already uses it. Plenty of working systems do, and someone has to look after them.

### Keras: the friendly layer on top

**Keras**, created by François Chollet in 2015, is the easiest of these to read. You list the layers, say how to train, and call `fit`. For years it was part of TensorFlow. **Keras 3** is a separate project that can run on several engines: JAX, PyTorch or TensorFlow for training, and a couple more for running finished models.

### Example 5: one program, two engines

This trains a network to read the 8 × 8 handwritten digits from [Day 4](/blog/day-4-deep-learning/#a-real-example-reading-handwritten-digits). The engine is chosen by a single setting at the top. It needs `pip install keras scikit-learn`, plus `jax` and `torch` for the two engines.

```python
import os, sys
os.environ["KERAS_BACKEND"] = sys.argv[1] if len(sys.argv) > 1 else "jax"   # must come before importing keras
import keras
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

keras.utils.set_random_seed(0)
images, labels = load_digits(return_X_y=True)
X_train, X_test, y_train, y_test = train_test_split(images / 16, labels, test_size=0.25, random_state=0, stratify=labels)

model = keras.Sequential([
    keras.Input(shape=(64,)),
    keras.layers.Dense(64, activation="relu"),
    keras.layers.Dense(10, activation="softmax"),
])
model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
model.fit(X_train, y_train, epochs=30, batch_size=32, verbose=0)

loss, accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"engine: {keras.backend.backend():<6} knobs: {model.count_params()}   correct on {len(y_test)} unseen digits: {accuracy:.1%}")
```

Running `python digits.py jax` and then `python digits.py torch` gives:

```text
engine: jax    knobs: 4810   correct on 450 unseen digits: 96.7%
engine: torch  knobs: 4810   correct on 450 unseen digits: 96.9%
```

Same code, same 4,810 knobs, nearly the same score. The tiny gap comes from each engine doing its random choices and its rounding slightly differently. That's good to remember when someone claims a model is better in one framework than another: **the framework doesn't make the model smarter**. Data and design do that.

### JAX

**JAX** is a newer library from Google, first released in 2018. It looks like NumPy, with superpowers: it can work out gradients, compile your function so that it runs fast, and spread it over many chips. Google uses it for its own large models. It asks you to write in a stricter, more mathematical style, so it's usually a second framework, not a first.

### The four side by side

| | PyTorch | TensorFlow | Keras 3 | JAX |
|---|---|---|---|---|
| Public since | 2017 | 2015 | 2015; version 3 in 2023 | 2018 |
| Looked after by | PyTorch Foundation (Linux Foundation) | Google | Google and the Keras community | Google |
| Feels like | Ordinary Python | Its own system | A recipe | NumPy with strict rules |
| Current state | Very active | Fixes and updates only | Active | Active |
| Latest version, January 2027 | 2.16 | 2.22 | 3.16 | 0.12 |
| Best for | Learning, research, open models | Existing systems | Quick, readable models | Large-scale and research work |

### scikit-learn and the quiet workhorses

Not everything is deep learning. For tables of numbers, short texts and everyday predictions, these are often the right answer, as [Day 5](/blog/day-5-generative-ai/#is-generative-ai-replacing-traditional-ai) argued:

| Tool | What it's for |
|---|---|
| **scikit-learn** | Classic machine learning. We've used it since Day 1. Simple, fast, and runs on any laptop |
| **XGBoost**, **LightGBM** | Large groups of decision trees. Very strong on tables of data, such as sales or loan records |
| **pandas**, **Polars** | Loading, cleaning and reshaping data, where much of the real work is |
| **NumPy** | Fast arithmetic on lists of numbers. Most of the others build on it or copy its style |
| **Matplotlib** | Charts |
| **Jupyter** | Notebooks that mix code, results and notes. Great for exploring |

### Hugging Face: the library of models

**Hugging Face** runs a website, the **Hub**, where people share trained models. [By its own count](https://huggingface.co/docs/hub) it now holds over 3 million models and a million datasets. Its Python library, **Transformers**, loads one in a few lines. This needs `pip install "transformers[torch]"` and downloads a model the first time, so no output is shown:

```python
from transformers import pipeline

# Downloads the model the first time, then runs on your own computer
classify = pipeline("zero-shot-classification", model="facebook/bart-large-mnli")
print(classify("the router light is red and nothing loads",
               candidate_labels=["billing problem", "internet problem", "account problem"]))
```

It's the same job as Example 1 with no training examples at all: you just name the choices. That's convenient, but the model is thousands of times larger than ours, and slower. If you have examples, compare the two on your own test set before deciding.

Two things to know. Since version 5, [Transformers works with PyTorch only](https://huggingface.co/blog/transformers-v5); its TensorFlow versions are gone, and many older tutorials no longer run. And anyone can upload to the Hub, so check three things before using a model: **who made it, what its licence allows, and what its model card says about its limits**.

### LangChain, LangGraph and friends

These live two floors up. They don't train models. They help you build apps around language models: prompts, tools, memory, documents and agents.

**LangChain**, started by Harrison Chase in October 2022, is the best known. Its early versions tried to cover everything and changed often, so many online examples are out of date. Since version 1, it centres on one function, `create_agent`. This is [Day 8's agent loop](/blog/day-8-ai-agents/#the-agent-loop-think-act-observe), ready made. **It needs an API key, so no output is shown:**

```python
# pip install langchain "langchain[anthropic]", then set ANTHROPIC_API_KEY
from langchain.agents import create_agent

def order_status(order_id: str) -> str:
    """Look up where an order is."""                 # the model reads this description
    return {"A17": "out for delivery"}.get(order_id, "no such order")

agent = create_agent(
    model="anthropic:claude-haiku-5-5",              # "provider:model"; names change often
    tools=[order_status],
    system_prompt="You help customers of a small shop. Look things up; never guess.",
)
result = agent.invoke({"messages": [{"role": "user", "content": "Where is order A17?"}]})
print(result["messages"][-1].content)
```

Compare it with the long version in Day 8. The loop, the tool descriptions and the message handling have all disappeared inside `create_agent`. So have the details you might need when something goes wrong.

| Tool | What it's for |
|---|---|
| **LangChain** | A quick start on agents and LLM apps, with one way to talk to many providers |
| **LangGraph** | From the same team, one level lower. You draw the steps as a graph and control exactly what happens when. LangChain's agents run on it |
| **LlamaIndex** | Connecting language models to your documents: [RAG](/blog/day-7-ai-technologies/#how-rag-works-step-by-step) above all |
| **Haystack** | Building search and RAG pipelines |
| **CrewAI** | Teams of agents with different roles |
| **Providers' own kits** | OpenAI, Anthropic, Google and others publish agent toolkits for their models |
| **MCP** | Not a framework but a [shared standard](/blog/day-8-ai-agents/#standards-that-connect-agents-to-the-world) for connecting tools, and most of the above support it |

### Do you need a framework at all?

For language model apps, often not at first. A single call is a few lines with the provider's own library, and Example 3's wrapper is about thirty more.

| Use plain code when | Use a framework when |
|---|---|
| The app makes one or two model calls | There are many steps, tools or agents |
| You're learning how it works | You've built it by hand once and know what it does |
| You want to see and control every prompt | You want ready-made memory, streaming, approvals and tracing |
| You use one provider | You need to switch between several |

A fair rule: **use a framework to save yourself work you understand, not to avoid understanding it.** When an agent does something strange, you'll need to see the exact text that went to the model, and a framework can hide it.

Deep learning is different. There, always use a framework. Writing your own gradients is a fine exercise and a poor plan.

### Running models yourself

| Tool | What it does | Who it's for |
|---|---|---|
| **Ollama** | Downloads and runs open language models on your own computer with one command | Learners, and private or offline use |
| **vLLM** | Serves an open model to many users at once, fast | Teams with GPU servers |
| **ONNX Runtime** | Runs a trained model from almost any framework, in a common file format | Putting models into products |
| **LiteRT**, **ExecuTorch** | Run models on phones and small devices | App makers |

Ollama is the easiest way to feel how this works: one command, and a small model is answering you with the wifi switched off. Don't expect it to match the largest models. It has to fit in your laptop's memory.

### How we got here

<figure class="fig" style="--cycle: 12s">
<div class="fig-art">
<svg viewBox="0 0 640 268" role="img" aria-labelledby="g9g-t g9g-d">
<title id="g9g-t">AI tools on a timeline, 2007 to 2026</title>
<desc id="g9g-d">A horizontal line with eight marks. 2007, scikit-learn begins. 2015, Keras and TensorFlow. 2017, PyTorch. 2018, JAX, and Hugging Face's Transformers library. 2022, LangChain, and PyTorch moves to the Linux Foundation. 2023, Keras 3 runs on several engines. 2025, LangChain reaches version 1. 2026, TensorFlow moves to fixes only.</desc>
<path class="s-line" d="M24 138H616"/>
<path class="s-flow" pathLength="100" d="M24 138H616"/>
<circle class="s-mark" cx="44" cy="138" r="6"/>
<path class="s-faint" d="M44 132V96"/>
<text class="t-mono" x="28" y="70">2007</text>
<text class="t-small" x="28" y="88">scikit-learn begins</text>
<circle class="s-mark" cx="176" cy="138" r="6"/>
<path class="s-faint" d="M176 144V172"/>
<text class="t-mono" x="132" y="188">2015</text>
<text class="t-small" x="132" y="206">Keras,</text>
<text class="t-small" x="132" y="222">TensorFlow</text>
<circle class="s-mark" cx="246" cy="138" r="6"/>
<path class="s-faint" d="M246 132V96"/>
<text class="t-mono" x="226" y="70">2017</text>
<text class="t-small" x="226" y="88">PyTorch</text>
<circle class="s-mark" cx="288" cy="138" r="6"/>
<path class="s-faint" d="M288 144V172"/>
<text class="t-mono" x="246" y="188">2018</text>
<text class="t-small" x="246" y="206">JAX,</text>
<text class="t-small" x="246" y="222">Transformers</text>
<circle class="s-mark" cx="424" cy="138" r="6"/>
<path class="s-faint" d="M424 132V112"/>
<text class="t-mono" x="342" y="52">2022</text>
<text class="t-small" x="342" y="70">LangChain; PyTorch</text>
<text class="t-small" x="342" y="86">joins the Linux</text>
<text class="t-small" x="342" y="102">Foundation</text>
<circle class="s-mark" cx="464" cy="138" r="6"/>
<path class="s-faint" d="M464 144V172"/>
<text class="t-mono" x="384" y="188">2023</text>
<text class="t-small" x="384" y="206">Keras 3: pick</text>
<text class="t-small" x="384" y="222">your engine</text>
<circle class="s-mark" cx="536" cy="138" r="6"/>
<path class="s-faint" d="M536 132V96"/>
<text class="t-mono" x="494" y="70">2025</text>
<text class="t-small" x="494" y="88">LangChain 1.0</text>
<circle class="s-dot" cx="576" cy="138" r="6"/>
<path class="s-faint" d="M576 144V172"/>
<text class="t-mono" x="500" y="188">2026</text>
<text class="t-small" x="500" y="206">TensorFlow:</text>
<text class="t-small" x="500" y="222">fixes only</text>
<text class="t-small" x="24" y="254">Most of the tools in this tour are about ten years old, or younger.</text>
</svg>
</div>
<figcaption><b>Fig. 07</b> <span>Two decades of AI tools. Names rise and fall quickly, so learn the ideas underneath: they've changed far less.</span></figcaption>
</figure>

The lesson of this picture isn't "always use the newest". It's that **tools age faster than ideas**. Gradients, layers, training and testing work the same way in every framework on this page. Someone who understood them in TensorFlow in 2016 could pick up PyTorch in a week.

It also explains why so many tutorials fail. If copied code gives an error, check its date and the versions it was written for before you blame yourself.

### How to choose

| You want to | Start with |
|---|---|
| Predict or sort using a table or short texts | scikit-learn |
| Learn deep learning properly | PyTorch |
| Train a simple network with the least code | Keras |
| Use an existing open model | Hugging Face Transformers, or Ollama for chatting on your laptop |
| Add writing, summarising or answering to an app | A provider's API and plain Python |
| Answer questions from your own documents | Plain Python first, then LlamaIndex or LangChain |
| Build an agent with many steps | LangChain to begin, LangGraph for control |
| Show someone a demo this afternoon | Streamlit or Gradio |
| Offer your model to other programs | FastAPI |
| Maintain a system already built in TensorFlow | TensorFlow |

When two tools both fit, pick the one with clearer documentation and the one your teammates know. That matters more than any speed chart.

### A learning path that works

1. **Python basics**: lists, dictionaries, functions, files. Two to four weeks is enough to begin.
2. **NumPy and pandas**: load a real table and answer a question with it.
3. **scikit-learn**: train, test, and learn why unseen data matters.
4. **One small app**: put that model behind FastAPI or Streamlit and send a friend the link.
5. **An LLM API**: call it, check the answer, handle failure, as in Example 3.
6. **PyTorch**: when you're curious about what's inside.
7. **Frameworks such as LangChain**: once you've built a small version by hand.

Finish small things. One plain app that somebody really uses will teach you more than five half-watched courses.

### Common mix-ups

| Mix-up | What's true |
|---|---|
| "LangChain competes with PyTorch." | They're on different floors. One builds apps around models, the other builds models |
| "TensorFlow is dead." | It still gets fixes and runs in many products. It's just not where new work is heading |
| "Keras is part of TensorFlow." | It used to be. Keras 3 is its own project and runs on several engines |
| "I need a GPU to start." | All five examples today ran on an ordinary processor. You need a GPU for large models |
| "A better framework gives a better model." | Example 5 got nearly the same score on two engines |
| "Hugging Face is a model." | It's a company with a website and libraries. The models there come from thousands of people |
| "Open model means free to use for anything." | Each one has a licence, and some restrict business use. Read it |
| "I have to learn them all." | Learn one well. The second takes a fraction of the time |

---

## Day 9 in one minute

* An AI app is **mostly ordinary software**. The model is one box; the code around it checks the input, checks the answer and has a plan B.
* There are **three ways to get a model**: train a small one, run an open one, or call one through an API. Pick by the job, not by fashion.
* Work in steps: define the job, collect examples, build the simplest version, test on unseen cases, wrap it, ship it, watch it.
* A model always answers, even when nothing fits. Use its **confidence** and hand doubtful cases to a person (Examples 1 and 2).
* Wrap every LLM call with **retries, checks, a cache and a fallback** (Example 3), and measure quality with **evals**, not good feelings.
* Keep **keys out of code**, treat model output as untrusted, and set limits before launch.
* Deep learning frameworks give you **automatic gradients, speed and ready-made parts**. PyTorch's gradients matched our hand-worked ones (Example 4).
* **PyTorch** is the usual starting point today, **Keras** is the friendliest, **JAX** suits large-scale work, and **TensorFlow** now gets only fixes and updates.
* **LangChain** and **LangGraph** sit higher up: they build apps and agents around models. Use a framework to save work you understand.

## Test yourself

Click a question to see the answer.

<details>
<summary>1. Why is most of an AI app ordinary code rather than AI?</summary>
<p>Because a model can be wrong, slow or unavailable, and its mistakes look just like its correct answers. Ordinary code has to check the input, prepare it, check the answer, log what happened and decide what to do when the model fails. In Example 2, three of the four requests were handled by plain code and only one relied on the model's answer.</p>
</details>
<details>
<summary>2. In Example 1, the model sent "do you have a shop in Sylhet" to the account team. Why, and what did Example 2 do about it?</summary>
<p>A classifier must choose one of the labels it was trained on; it has no "none of these". It picked account with only 46% confidence. Example 2 added a rule: below 60%, the message goes to a person instead of a team.</p>
</details>
<details>
<summary>3. Name the four protections in Example 3's wrapper, and one failure each of two of them handles.</summary>
<p>Retries with longer and longer waits (a busy service), checks on the answer's shape and values (a reply that isn't JSON, or a team called "finance" that doesn't exist), a cache (paying twice for the same question), and a fallback to a person (every try failing).</p>
</details>
<details>
<summary>4. What is an eval, and when should you run one?</summary>
<p>A set of realistic inputs with acceptable answers, used to score an AI app. Run it every time the code, the prompt, the model or the data changes, and compare the score with the previous one. Add real mistakes to the set as you find them.</p>
</details>
<details>
<summary>5. What does loss.backward() do in PyTorch?</summary>
<p>It works out the gradient of the loss for every knob in the network, which tells the optimizer which way to turn each one. Example 4 showed that the result matches gradients worked out by hand, apart from rounding.</p>
</details>
<details>
<summary>6. Should you start a new project in TensorFlow in 2027?</summary>
<p>Usually not. Google says TensorFlow now gets only security fixes, critical bug fixes and dependency updates, and it recommends other tools for new generative AI work. It remains a sensible choice for looking after systems that already use it.</p>
</details>
<details>
<summary>7. A friend asks, "Should I learn PyTorch or LangChain?" What would you say?</summary>
<p>They do different jobs. PyTorch is for building and training models. LangChain is for building apps and agents around models that already exist. So ask what they want to make. For an app that uses an existing language model, neither is needed on day one: plain Python and a provider's API are enough to start.</p>
</details>

---

**Next: Day 10 – Future of AI**, coming tomorrow: where AI is already at work in healthcare, finance, business and technology, and the opportunities, risks and open questions ahead.
