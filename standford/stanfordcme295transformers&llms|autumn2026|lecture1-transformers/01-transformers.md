# CME295 Lecture 1 — Transformers

> **Date:** 2026-12-26 · **Updated:** 2027-01-02 · **Source:** Stanford CME295 (Afshine & Shervine Amidi), Autumn 2026, Lecture 1 — [video](https://www.youtube.com/watch?v=114i2Kz-LZA) · [slides](https://cme295.stanford.edu/slides/fall26-cme295-lecture1.pdf)

**The lecture in one line:** computers need text as numbers, and each method here fixes a weakness of the one before it, ending at the Transformer.

```mermaid
flowchart LR
    A["One-hot<br/>no meaning"] --> B["Word2vec<br/>meaning, but no context or order"]
    B --> C["RNN / LSTM<br/>order, but slow and forgetful"]
    C --> D["Attention, 2014<br/>direct links to the input"]
    D --> E["Transformer, 2017<br/>attention replaces recurrence"]
```

## Watch Guide

Click a time to jump to that point in the video.

| Time | Topic | Section |
|---|---|---|
| [0:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=0s) | Welcome, who it is for, logistics, exams | [0](#0-why-learn-this-ai-literacy) |
| [12:42](https://www.youtube.com/watch?v=114i2Kz-LZA&t=762s) | Timeline: 2010s to agents | [1](#1-how-we-got-here) |
| [16:56](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1016s) | Tokenization (BPE at 27:58, special tokens at 31:40) | [2](#2-tokenization) |
| [37:27](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2247s) | One-hot, Word2vec | [3](#3-word-representation) |
| [48:26](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2906s) | RNN, LSTM | [4](#4-rnns-and-lstms) |
| [55:18](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3318s) | Attention | [4](#4-rnns-and-lstms) |
| [57:16](https://www.youtube.com/watch?v=114i2Kz-LZA&t=3436s) | Self-attention, then Q / K / V | [5](#5-self-attention) |
| [1:09:35](https://www.youtube.com/watch?v=114i2Kz-LZA&t=4175s) | Transformer architecture, encoder, decoder | [6](#6-transformer-architecture) |
| [1:22:16](https://www.youtube.com/watch?v=114i2Kz-LZA&t=4936s) | Computational tricks | [7](#7-the-tricks-that-make-it-work) |
| [1:27:35](https://www.youtube.com/watch?v=114i2Kz-LZA&t=5255s) | End-to-end example (Shervine) | [8](#8-end-to-end-example) |
| [1:40:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=6000s) | Closing Q&A | [9](#9-questions-asked-in-class) |

> 💡 **Exam hint from the lecture:** the attention formula in [section 5](#5-self-attention) *"can be important"*. They call it probably the most important formula for Transformers. This lecture is also one of the hardest for the number of new concepts, so feeling overloaded is normal.

## Key Concepts
- **AI literacy** — knowing how AI tools work, and what they are good and bad at, whatever your job.
- **Model** — a mathematical function with learned numbers (parameters) that turns input numbers into output numbers.
- **Corpus** — a large collection of text. A **training corpus** is the one a model or tokenizer learns from.
- **Inference** — using a trained model to get answers. "At inference time" means "while it is being used".
- **Token** — the unit of text a model reads (word, subword or character).
- **Parameter (weight)** — one adjustable number inside a model, set by training.
- **Vocabulary** — the fixed list of all tokens a model knows, each with an ID number.
- **Out-of-vocabulary (OOV)** — text that has no matching token in the model's vocabulary.
- **Sequence length (n)** — how many tokens a text becomes.
- **Embedding** — a learned vector that represents a token.
- **Hidden state** — an RNN's running summary of what it has read so far.
- **Self-attention** — each token builds its new vector as a weighted average over all tokens.
- **Query / Key / Value** — what I'm looking for / what I can be matched on / what I pass on.
- **Encoder** — computes meaningful, context-aware embeddings of the input.
- **Decoder** — generates the output one token at a time.
- **Causal mask** — stops a token from seeing future tokens.

## Explanation

### 0. Why learn this: AI literacy

[Around 2:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=120s) the lecturer names three groups the class is for: people aiming at a research career, people building personal projects, and **anyone who needs AI literacy**. Their point: whatever your role, knowing how these tools work is becoming increasingly important.

It is a reason to take the course, not a technical part of the Transformer. But this lecture's ideas explain everyday LLM behaviour (these links are mine, not from the lecture):

| From this lecture | What it helps you understand |
|---|---|
| Tokenization | why usage is priced per token, and why models can slip on spelling or counting letters |
| Next-token prediction | why an answer can sound confident and still be wrong |
| Attention's n × n table | why very long inputs cost more and run slower |
| Softmax probabilities | why the same prompt can give different answers |

### Background: what is a "model"?

> My question: *"it also mentioned Model dont understand text. But didnt explained or introduced what is Model?"*

The lecture never defines it; it assumes basic machine learning. This explanation is added background.

A **model** is a mathematical function: numbers go in, calculations happen, numbers come out. The calculations use **parameters** (also called weights), which are learned from examples instead of being written by a programmer.

```mermaid
flowchart LR
    T["Text"] --> K["Tokens as numbers"] --> M["MODEL<br/>multiply and add using<br/>learned parameters"] --> P["Probabilities"] --> N["Next token"]
    P -. "training only: compare with the right answer, adjust parameters" .-> M
```

- **Training:** guess, measure the error (the *loss*), adjust the parameters, repeat many times.
- **Inference:** the parameters stay fixed and the model is just used.
- **Why it "doesn't understand text":** it can only do maths, and you can't multiply the word "cute". So text becomes tokens, then vectors.

| Word | Meaning | Example |
|---|---|---|
| Architecture | the design of the calculations | Transformer, RNN |
| Model | an architecture plus its learned parameters | GPT, Claude, Llama |
| App | a product built around a model | ChatGPT, Claude Code |

**Training time vs inference time**

Here "time" means a **phase** in the model's life, not a number of seconds. Like a student: training is studying, inference is sitting the exam.

```mermaid
flowchart LR
    A["TRAINING TIME<br/>reads huge amounts of text<br/>parameters change"] --> B["Parameters frozen"] --> C["INFERENCE TIME<br/>you send a prompt<br/>parameters only used"]
```

| | Training time | Inference time |
|---|---|---|
| Who does it | the people building the model | everyone who uses it |
| How often | once, plus occasional updates | on every prompt |
| Correct answer known? | yes, so errors can be measured | no, the model has to predict |
| Parameters | change | stay fixed |

**Why the lecturer mentions it** ([22:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1320s)): with word-level tokens, a word never seen at training time has no learned vector. If it then shows up at inference time, the model can't represent it. That is the *out-of-vocabulary* problem. Example: trained on `teddy`, then a user types `tedi`, which becomes `[UNK]`.

More detail: [Inference — The Basics](../../chapter-01/llms/05-inference.md).

**Corpus and training corpus**

A **corpus** (plural *corpora*) is a large collection of text, such as all of Wikipedia. The word comes from Latin for "body": a body of text. A **training corpus** is the collection something actually learns from. If the model is a student, the corpus is everything it has read.

| Example | Training corpus |
|---|---|
| Original Transformer (English to German) | about 4.5 million sentence pairs |
| GPT-2 | about 8 million web pages (40 GB of text) |
| Llama 3 | about 15 trillion tokens |

Typical sources: web pages, books, Wikipedia, code, papers, forums.

**It is used twice**, and the two corpora can be different:

```mermaid
flowchart LR
    C["Training corpus"] --> T["1. Train the tokenizer<br/>count frequent pairs"] --> V["Vocabulary"]
    C --> M["2. Train the model<br/>predict the next token"] --> P["Parameters"]
    V --> M
```

**The corpus shapes the model**

| If the corpus... | Then the model... |
|---|---|
| has little Hindi | splits Hindi into many tokens and is weaker at it |
| has lots of code | is better at code |
| ends at a certain date | doesn't know later events (*knowledge cutoff*) |
| contains errors or bias | can repeat them |

That is why corpora are cleaned first: duplicates, spam and low-quality pages are removed.

**Corpus vs dataset:** *dataset* is any collection of data (images, tables, text). *Corpus* means a collection of language. For text, people use both words.

**What does a model physically look like?**

> My question: *"how does a model looks like for someone curious and heard model houndred of times"*

**Files on a disk.** Almost all of it is one big file of numbers. These are the main files of the real [GPT-2 (small)](https://huggingface.co/openai-community/gpt2/tree/main), free to download:

| File | Size | What it is |
|---|---|---|
| `model.safetensors` | 548 MB | **the parameters**: about 124 million learned numbers |
| `config.json` | 665 bytes | the settings: 12 layers, 12 heads, vectors of size 768 |
| `vocab.json` | 1 MB | the vocabulary: token ↔ ID |
| `merges.txt` | 0.5 MB | the BPE merge rules |

Inside the big file are named grids of numbers (matrices):

| Name in the file | Shape | What it is |
|---|---|---|
| `wte.weight` | 50257 × 768 | embedding table, one row per token |
| `wpe.weight` | 1024 × 768 | position embeddings (learned) |
| `h.0.attn.c_attn.weight` | 768 × 2304 | layer 0: `W_Q`, `W_K`, `W_V` side by side (3 × 768) |
| `h.0.mlp.c_fc.weight` | 768 × 3072 | layer 0: feed-forward network |
| … | | the same set again for layers 1 to 11 |

The row for `␣reading` (ID 3555) really starts like this: `[-0.048, -0.134, 0.023, 0.072, -0.109, -0.123, …]`. No single number has a readable meaning; the behaviour comes from all of them together.

```mermaid
flowchart LR
    subgraph DISK["Model files"]
        direction TB
        V["Vocabulary"]
        W["Parameters"]
        C["Config"]
    end
    DISK --> R["A program loads them<br/>and does the maths"]
    T["Your text"] --> R --> O["Next token"]
```

- **It does nothing alone.** Like a music file needs a player, a model needs a program to run it.
- **It has no stored copy of its training text as documents**, and no list of facts to look up: just numbers. (It can still memorise and repeat some passages.)
- **Open vs closed:** you can download open models such as GPT-2 or Llama. Closed ones such as Claude run on the company's servers, and you only send text and get text back.

**Parameters in simple words**

A parameter is **one adjustable number inside the model**. Think of a sound mixer with millions of knobs: training turns each knob a little at a time until the output sounds right, then the knobs are locked.

The smallest possible model has one parameter, `w`:

```text
output = w × input          goal: input 3 should give 12

w = 2    →  3 × 2 = 6       too low, turn w up
w = 3    →  3 × 3 = 9       closer, turn w up
w = 4    →  3 × 4 = 12      correct, keep w = 4
```

Nobody typed in the 4: it was *learned* from the example. An LLM does the same with millions or billions of parameters at once.

```mermaid
flowchart LR
    A["Start with<br/>random numbers"] --> B["Predict"] --> C["Measure error"] --> D["Nudge every<br/>parameter slightly"] --> B
    C -- "good enough" --> E["Freeze: ready to use"]
```

| Not the same thing | Who sets it | Example |
|---|---|---|
| **Parameter** | training | a number in the embedding table, `W_Q` or the feed-forward network |
| **Hyperparameter** | people, before training | 12 layers, vector size 768 |
| **Input** | you, on every use | your prompt |

- **Where they are in GPT-2 small (124 million):** about 46% feed-forward, 31% embedding table, 23% attention.
- **"7B model"** means 7 billion parameters. At 2 bytes each, that is about 14 GB.
- **More parameters** means more capacity to learn, but also more memory, cost and time. Good data matters too, so bigger is not always better.
- **Chatting doesn't change them.** Your prompt only changes the input; the parameters stay frozen.

More detail: [Parameters, Hyperparameters & Sampling](../../chapter-01/llms/04-parameters.md).

The closest the lecture comes is the small network in [Word2vec](#3-word-representation) ([40:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2400s)): one-hot input, matrix multiplications, probabilities out, then weights updated. That is a complete tiny model.

### 1. How we got here

```mermaid
timeline
    2010s : Task-specific NLP models : sentiment, translation, entity recognition
    2017 : Attention Is All You Need : the Transformer
    2022 : ChatGPT : conversational era
    Now : Claude Code, Cursor, Codex, Antigravity : agentic era
```

**Why 2017 was the turning point:** the Transformer is *scalable*. Give it more data, compute and parameters, and it improves far more than earlier models did.

Common NLP task shapes (in the 2010s, usually one separate model per task):

| Shape | Output | Example |
|---|---|---|
| Classification | one label | sentiment |
| Multi-classification | many labels | named entity recognition |
| Generation | new text | translation |

### 2. Tokenization

Running example: *"A cute teddy bear is reading."*, split three ways (`##` marks a piece that continues a word, `_` is a space):

```text
Word        A | cute | teddy | bear | is | reading | .                     7 tokens
Subword     A | cute | ted | ##dy | bear | is | read | ##ing | .           9 tokens
Character   A|_|c|u|t|e|_|t|e|d|d|y|_|b|e|a|r|_|i|s|_|r|e|a|d|i|n|g|.     29 tokens
```

| Level | Pros | Cons |
|---|---|---|
| **Word** (token = word) | simple, interpretable | vocabulary may be large; doesn't leverage word roots (`bear` / `bears`); risk of out-of-vocabulary |
| **Character** (token = character) | robust to CASing and misspellings; small vocabulary | much longer sequences; much slower computations; embeddings not interpretable |
| **Subword** (token = subword) | leverages word roots; learned from the data; shorter sequences than characters | extra work (the tokenizer must be trained); efficiency depends on the training corpus |

**"Model complexity is a function of sequence length"** ([24:55](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1495s)): *complexity* here means how much computation the model does, and *sequence length* is the number of tokens in the text. More tokens, more work. In a Transformer, attention compares every token with every token:

| Tokens (n) | Comparisons (n × n) |
|---|---|
| 7 (words) | 49 |
| 29 (characters) | 841, about 17× more for the same sentence |

**The trade-off:** smaller units give a smaller vocabulary but longer sequences. Subword is the middle ground and by far the most popular today.

**Why roots matter:** with word-level tokens, `bear` and `bears` are unrelated entries, and nothing guarantees they get similar vectors. With subwords they can share the token `bear`.

**BPE (byte pair encoding) in simple terms**

BPE is a type of **subword tokenizer**. It *learns* which tokens should be in the vocabulary: start from an initial set of tokens, find the pair that appears together most often in the training data, and give that pair its own token. ([28:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1680s))

1. **Start:** the initial vocabulary is all the letters: `a b c … z` (26 tokens).
2. **Count pairs** in the training data: *"**an** idea, **an** amazing course"*. Inside the words, `a` + `n` appears 2 times and every other pair only once.
3. **Merge:** add `an` as a new token. The vocabulary is now `a b c … z an` (27 tokens).
4. **Repeat** until the vocabulary reaches the size you chose. That is the **final vocabulary**.

```text
before   a n   i d e a ,   a n   a m a z i n g   c o u r s e
after    an    i d e a ,   an    a m a z i n g   c o u r s e
```

- `a` and `n` stay in the vocabulary; `an` is added, not swapped in.
- The text now needs fewer tokens, so the sequence is shorter.
- With real training data, frequent pieces keep growing: `i` + `n` → `in`, then `in` + `g` → `ing`.

The same process as a picture:

```mermaid
flowchart LR
    A["Start: single letters"] --> B["Find the most frequent pair<br/>e.g. a + n"]
    B --> C["Add merged token 'an'<br/>to the vocabulary"]
    C --> D{"Target vocabulary<br/>size reached?"}
    D -- "no" --> B
    D -- "yes" --> E["Final vocabulary"]
```

- Modern LLM vocabularies are on the order of **hundreds of thousands** of tokens, covering many languages.
- Train the tokenizer on text like your real use case (e.g. all the languages you need). Otherwise sequences get longer and the model slower.

**BPE worked example with two merges.** Tiny corpus: `hug` ×10, `pug` ×5, `hugs` ×5.

| Step | Most frequent pair | New token | Words now look like |
|---|---|---|---|
| Start | – | – | `h u g` · `p u g` · `h u g s` |
| 1 | `u` + `g` (20 times) | `ug` | `h ug` · `p ug` · `h ug s` |
| 2 | `h` + `ug` (15 times) | `hug` | `hug` · `p ug` · `hug s` |

**Using it on new text:** training happens once and saves the merge rules in order. New text is split into letters, then the same merges are replayed. `pugs` was never in the corpus, yet it works:

```text
p u g s   →  merge 1 (u + g)   →  p ug s   →  merge 2 (h + ug) doesn't apply   →  p | ug | s
```

With word-level tokens, `pugs` would have been `[UNK]`.

Back to the corpus: `hug` is one token, and `hugs` reuses it as `hug` + `s`: that is "leveraging the root".

**Subword methods you will hear about** (the lecture covers only BPE):

| Method | Idea | Used by |
|---|---|---|
| **BPE** | keep merging the most *frequent* pair | GPT models, Llama 3 |
| **WordPiece** | merge the pair that best improves the *likelihood* of the text | BERT (the `##` style) |
| **Unigram** | start with too many tokens, *remove* the least useful | T5 |

**Byte-level** is a variation: start from the 256 possible bytes instead of letters. Any text, including emoji and every script, can then be represented, so there is no `[UNK]`. GPT-2 uses byte-level BPE.

**What does a vocabulary look like?**

> My question: *"how does a vocabulary looks like - is it a dataset or table or what"*

It is a **fixed two-column list: token ↔ ID**, usually saved as a small file next to the model. Real entries from GPT-2's vocabulary (50,257 tokens):

| ID | Token |
|---|---|
| 0 | `!` |
| 32 | `A` |
| 262 | `␣the` |
| 3555 | `␣reading` |
| 50256 | `<\|endoftext\|>` (special token) |

(`␣` is a space: here it is part of the token.) There are no meanings or definitions in it, unlike a dictionary.

Three things that are easy to confuse:

| Thing | What it is | Used for |
|---|---|---|
| **Dataset (corpus)** | huge amount of raw text | building the vocabulary and training the model |
| **Vocabulary** | list of token ↔ ID | turning text into IDs, and IDs back into text |
| **Embedding table** | one vector per ID | turning IDs into vectors ([section 3](#3-word-representation)) |

```mermaid
flowchart LR
    DS["Dataset<br/>raw text"] -- "BPE, done once" --> VO["Vocabulary<br/>token and ID"]
    TX["Your text"] --> VO -- "IDs" --> EM["Embedding table<br/>ID and vector"] --> VE["Vectors"]
```

**Sequence length: how many tokens your text becomes**

It counts *tokens*, not words or letters, so the same text has a different length under a different vocabulary ([19:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1140s)).

*"A cute teddy bear is reading."*, measured with real vocabularies:

| Vocabulary | Size | "teddy" becomes | Sequence length n | Attention scores (n × n) |
|---|---|---|---|---|
| Characters | ~100 | `t` `e` `d` `d` `y` | 29 | 841 |
| GPT-2 | 50,257 | `␣t` `eddy` | 8 | 64 |
| `o200k_base` (newer OpenAI) | 200,019 | `␣teddy` | 7 | 49 |

**Why it matters**
- **Speed:** attention compares every token with every token, so 2× the length means about 4× the scores.
- **Cost:** API usage is priced per token.
- **Limit:** the context window is a maximum number of tokens. GPT-2 stops at 1,024.

**How the vocabulary changes it:** if a piece of text is in the vocabulary, it takes one token. If not, it is broken into smaller pieces that are.

```mermaid
flowchart LR
    A["Piece of text"] --> B{"In the<br/>vocabulary?"}
    B -- "yes" --> C["1 token<br/>short sequence"]
    B -- "no" --> D["Split into smaller pieces<br/>longer sequence"]
    D --> E["Slower, costs more,<br/>fills the context sooner"]
```

**Size is not everything: it must match your text.** GPT-2's vocabulary was built mostly from English:

| Same meaning in | GPT-2 | `o200k_base` |
|---|---|---|
| English: A cute teddy bear is reading. | 8 | 7 |
| French: Un ours en peluche mignon lit. | 11 | 9 |
| Hindi: एक प्यारा टेडी बियर पढ़ रहा है। | **47** | **12** |

The Hindi sentence is about 4× longer with GPT-2's vocabulary, so about 15× more attention scores. This is why the lecturer says to train the tokenizer on every language you need.

**Why not an enormous vocabulary, then?** Each token needs its own row in the embedding table and its own output probability, so the model gets bigger, and rare tokens are seen too seldom to be learned well.

**Special tokens**

Special tokens represent things we want to express in a sequence that are **not ordinary text**: "unknown piece here", "start", "end", "filler" ([31:40](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1900s)). Names vary by model.

**The unknown token `[UNK]`:** by convention, one dedicated token stands for any out-of-vocabulary piece of text. The lecture's slide, redrawn:

```mermaid
flowchart LR
    subgraph VOC["Vocabulary V"]
        direction TB
        v1["teddy"]
        v2["cute"]
        v3["bear"]
        v4["[UNK]"]
    end
    A["tedi"] -- "not in V" --> U["[UNK]"]
    B["bear"] -- "in V" --> C["bear"]
```

`[UNK]` is **itself in the vocabulary**, so it has an ID and a vector like any other token. That is what lets the model keep going instead of failing on an unknown word.

All the common ones:

| Token | Meaning |
|---|---|
| `[UNK]` | unknown, not in the vocabulary |
| `[BOS]` / `[EOS]` | beginning / end of sequence: `[BOS]` tells the model to start generating, `[EOS]` is how it says it has finished |
| `[PAD]` | filler so sequences in a batch have equal length (hardware likes equal shapes) |

**`[BOS]` and `[EOS]`: start and stop** ([32:55](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1975s))

```text
What a cute teddy bear!   →   [BOS] What a cute teddy bear ! [EOS]
```

They matter most when *generating* text:

```mermaid
flowchart LR
    A["We give: [BOS]<br/>start generating"] --> B["Model writes:<br/>What a cute teddy bear !"] --> C["Model outputs: [EOS]<br/>I have finished"] --> D["Program stops"]
```

Without `[BOS]` the model has nothing to predict the first word from. Without `[EOS]` the program doesn't know when to stop.

**`[PAD]`: filler to make lengths equal** ([33:55](https://www.youtube.com/watch?v=114i2Kz-LZA&t=2035s))

> My note: *"explaing padding properly as its confusing"*

One sentence alone needs no padding. It is needed when several sentences are processed **together** (a *batch*), which is much faster on a GPU. A batch is stored as one rectangular grid, and sentences have different lengths, so the short ones are filled up to the longest:

| | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 |
|---|---|---|---|---|---|---|---|---|
| Sentence 1 | `[BOS]` | What | a | cute | teddy | bear | ! | `[EOS]` |
| Sentence 2 | `[BOS]` | I | love | it | . | `[EOS]` | `[PAD]` | `[PAD]` |
| Sentence 3 | `[BOS]` | Hello | ! | `[EOS]` | `[PAD]` | `[PAD]` | `[PAD]` | `[PAD]` |

Now every row has 8 tokens: a clean 3 × 8 grid. Like packing items of different sizes into identical boxes and filling the gaps with paper.

- **Reading the slide:** the sentence has 8 tokens plus 3 `[PAD]`, so the target length there is 11, for example because another sentence in the batch has 11 tokens.
- **Does `[PAD]` change the meaning?** No. An *attention mask* marks real tokens as 1 and padding as 0, and the model ignores the 0s:

```text
tokens   [BOS]  Hello  !  [EOS]  [PAD]  [PAD]  [PAD]  [PAD]
mask       1      1    1    1      0      0      0      0
```

- **The cost:** padding takes up memory and computation for nothing, so sentences of similar length are often batched together.
- **`[EOS]` vs `[PAD]`:** `[EOS]` carries meaning ("finished"); `[PAD]` carries none.

**These names are not universal**
- **Not exhaustive:** chat models also have tokens that mark who is speaking, *user* or *assistant*.
- **Different conventions:** the same idea is written differently, and some models skip some tokens.

| Model | Start | End | Padding |
|---|---|---|---|
| This lecture | `[BOS]` | `[EOS]` | `[PAD]` |
| BERT | `[CLS]` | `[SEP]` | `[PAD]` |
| T5 | none | `</s>` | `<pad>` |
| GPT-2 | `<\|endoftext\|>` | `<\|endoftext\|>` | none by default |
| Llama 3 | `<\|begin_of_text\|>` | `<\|end_of_text\|>` | none by default |

(BERT's two only roughly match: they mainly mean "classification" and "separator".)

**Out-of-vocabulary (OOV)**

> My question: *"out of vocabulary? what does it mean, how it impacts etc"*

**In short:** a word found at inference time that was not in the vocabulary built at training time. (Usually because it never appeared in the training data, but rare words can also be left out to keep the vocabulary small.)

The vocabulary is fixed before the model is used. If your text contains something that isn't on the list, it has no ID, so no vector, so the model can't read it. The usual fallback is `[UNK]`.

The lecture's example ([32:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=1920s)), with a vocabulary of only `teddy`, `cute`, `bear`, `[UNK]`:

```text
"teddy bear"  →  teddy   bear
"tedi bear"   →  [UNK]   bear      the word is lost
```

**Impact**
- **Meaning is lost:** every unknown word becomes the same `[UNK]`. "I love **sushi**" and "I love **karate**" could both become "I love `[UNK]`".
- **Worse answers:** the missing word is often the important one, such as a name, a product or a new term.
- **Common causes:** typos, names, new slang, technical terms, other languages.

**How each tokenizer copes**

| Level | OOV risk | What happens to "tedi" |
|---|---|---|
| Word | high | `[UNK]` |
| Subword | very low | GPT-2 gives `␣t` + `edi` |
| Character | almost none | `t` `e` `d` `i` |

```mermaid
flowchart LR
    A["Unknown word: tedi"] --> B["Word-level"] --> C["UNK<br/>meaning lost"]
    A --> D["Subword"] --> E["t + edi<br/>all letters kept"]
```

**Today:** modern LLMs rarely hit true OOV, because their smallest units cover any text. The cost moves elsewhere: unusual words split into more tokens, so the sequence is longer.

**Don't confuse it with not *knowing* something.** A model can read a new product name perfectly well (no OOV) and still know nothing about it.

### 3. Word representation

**How a token becomes a vector:** the model keeps a **lookup table** (the embedding matrix) with one row of numbers per token in the vocabulary. The token's ID picks the row ([1:29:00](https://www.youtube.com/watch?v=114i2Kz-LZA&t=5340s)).

```mermaid
flowchart LR
    A["Token<br/>cute"] --> B["ID in vocabulary<br/>1"] --> C["Row 1 of the<br/>embedding table"] --> D["Vector<br/>0.8, 0.4"]
```

| ID | Token | Vector (d = 2, toy numbers) |
|---|---|---|
| 0 | A | `[0.2, 0.9]` |
| **1** | **cute** | **`[0.8, 0.4]`** |
| 2 | teddy bear | `[0.7, 0.5]` |

- **Table size:** V × d, one row per token. Real models use hundreds or thousands of numbers per row (512 in the original Transformer).
- **Where the numbers come from:** they start random and are adjusted during training, like any other parameter.
- **Link to one-hot:** multiplying a one-hot vector by this table gives exactly that row, so a lookup is a shortcut for the same maths.
- **Not context-aware yet:** the same token always gets the same row. Self-attention adds the context later.

The rest of this section is how we got to learned vectors.

**One-hot:** a vector of size V with a single 1. Any two different words are orthogonal, so their similarity is always 0. We want `teddy bear` to be close to `soft` and unrelated to `book`.

**Word2vec (2013):** train a small network on a *proxy task*, then keep its hidden layer as the embeddings. We don't care about the predictions themselves.

```mermaid
flowchart LR
    I["Input: one-hot<br/>size V<br/>1, 0, 0, 0, 0, 0"] --> H["Hidden: embedding<br/>size d<br/>0.2, 0.9"]
    H --> O["Output: probabilities<br/>size V<br/>0.2, 0.4, 0.1, ..."]
    O -. "compare with the true word, update weights" .-> H
```

In the lecture's example, the input is `A` and the correct next word is `cute`. The loss (cross-entropy) pushes the 0.4 for `cute` towards 1, and this repeats over the whole corpus. `d` is a size you choose, usually much smaller than `V`.

**The surprising result:** the hidden vectors end up meaningful. *Paris is to France what Berlin is to Germany.*

Two proxy tasks:

```mermaid
flowchart LR
    subgraph CBOW["CBOW: context predicts the word"]
        direction LR
        a1["cute"] --> t1["teddy"]
        a2["bear"] --> t1
    end
    subgraph SG["Skip-gram: word predicts its context"]
        direction LR
        t2["teddy"] --> b1["cute"]
        t2 --> b2["bear"]
    end
```

**What is still missing**
- **Context:** "bank" gets one vector, whether it's a river bank or a money bank. Likewise a sincere "cute" and a sarcastic "oh, how cute".
- **Order:** "the child is hugging the teddy bear" and "the teddy bear is hugging the child" use exactly the same embeddings.

### 4. RNNs and LSTMs

An RNN reads one token at a time and passes a **hidden state** forward, so order now matters.

```mermaid
flowchart LR
    h0(["a0"]) --> R1["RNN"] -- "a1" --> R2["RNN"] -- "a2" --> R3["RNN"] -- "a3" --> R4["RNN"]
    x1["A"] --> R1
    x2["cute"] --> R2
    x3["teddy bear"] --> R3
    x4["is"] --> R4
    R1 --> y1["cute"]
    R2 --> y2["teddy bear"]
    R3 --> y3["is"]
    R4 --> y4["reading"]
```

**Long-range dependency:** everything read so far is squeezed into one vector that keeps being modified. In *"My teddy bear is so cute. … **It** is 3 ft tall"*, the further back `teddy bear` is, the harder it is to recover what `it` means.

**Two problems underneath**
1. **Vanishing gradients:** the training signal is multiplied at every step back in time. With factors below 1 it fades: `0.9^50 ≈ 0.005`. Early words barely influence learning.
2. **Slow:** step 4 has to wait for step 3, so a sequence can't be processed in parallel.

**LSTM (1997)** adds a cell state `c` with gates that decide what to forget, update and output. It remembers longer, but is still sequential.

| Method | Pros | Cons |
|---|---|---|
| Word2vec | simple, intuitive embeddings | no order, not context-aware |
| RNN / LSTM | order matters, best results at the time | vanishing gradients, slow |

**Attention (2014)** began as an add-on for translation. Older seq2seq models squeezed the whole sentence into one vector and forgot parts of it. Attention adds **direct connections** to earlier tokens and lets the model learn which ones matter. To write the French word after *mignon*, it looks mostly at `reading`:

```mermaid
flowchart BT
    A["A"] -.-> L["next word: lit"]
    B["cute"] -.-> L
    C["teddy bear"] -.-> L
    D["is"] --> L
    E["reading"] ==> L
```

### 5. Self-attention

The Transformer's step: drop the recurrence and let tokens attend to each other directly.

The lecturer calls it *"attention, but on steroids"*: a token's vector becomes a function of **all** the tokens in the sequence, not of one running hidden state.

**Lecture example:** the query of `teddy bear` asks "what best describes me?". The key of `cute` matches well, so the new `teddy bear` vector takes a lot from the value of `cute`.

**Analogy (mine):** a library search. Your *query* is compared with each book's *key* (its label), and you take away a blend of the *values* (contents), mostly from the best matches.

```mermaid
flowchart TB
    Q["Query of 'teddy bear'"] --> S["1. Dot product with every key"]
    K["Keys of all tokens"] --> S
    S --> D["2. Divide by √d_k"]
    D --> F["3. Softmax: weights that sum to 1"]
    F --> W["4. Weighted average of values"]
    V["Values of all tokens"] --> W
    W --> N["New context-aware vector for 'teddy bear'"]
```

For one token, it is a weighted sum (before scaling and softmax):

$$
\text{new}_i = \sum_j (q_i \cdot k_j)\, v_j
$$

All tokens at once, as matrices:

$$
\text{Attention}(Q,K,V) = \text{softmax}\left(\frac{QK^T}{\sqrt{d_k}}\right)V
$$

| Piece | Why |
|---|---|
| `Q`, `K`, `V` | the input multiplied by learned matrices `W_Q`, `W_K`, `W_V` |
| `QKᵀ` | every query against every key: an n × n score table |
| `√d_k` | the variance of a dot product grows with `d_k`; dividing by its standard deviation keeps scores on a steady scale, so softmax gradients don't become tiny |
| softmax | turns each row into weights that sum to 1 |

**Follow the shapes** (n = number of tokens):

| Matrix | Shape |
|---|---|
| Input | n × d_model |
| `W_Q`, `W_K` | d_model × d_k (query and key sizes must match for the dot product) |
| `W_V` | d_model × d_v |
| `QKᵀ` | n × n: row = one query, column = one key |
| One head's output | n × d_v |
| After concatenating h heads and `W_O` | n × d_model, same as the input |

Because the shape comes out unchanged, layers can be stacked N times.

**Tiny worked example**, one query and three keys, `d_k = 4`:

```text
scores q·k       [1,    2,    4   ]
÷ √4 = 2         [0.5,  1,    2   ]
softmax          [0.14, 0.23, 0.63]
output           0.14·v1 + 0.23·v2 + 0.63·v3
```

**Why it wins:** any two tokens are one step apart (no fading over distance), and it is matrix multiplication, which GPUs do in parallel. The price is an n × n table, so cost grows quadratically with length.

### 6. Transformer architecture

Built for translation: the encoder reads English, the decoder writes French.

```mermaid
flowchart BT
    subgraph ENC["ENCODER, N layers: compute meaningful embeddings"]
        direction BT
        E1["Multi-head self-attention"] --> E2["Add & Norm"] --> E3["Feed-forward"] --> E4["Add & Norm"]
    end
    subgraph DEC["DECODER, N layers: generate next token"]
        direction BT
        D1["Masked multi-head self-attention"] --> D2["Add & Norm"] --> D3["Cross-attention"] --> D4["Add & Norm"] --> D5["Feed-forward"] --> D6["Add & Norm"]
    end
    IN["Input embedding + position"] --> E1
    OUT["Output embedding + position, starts at BOS"] --> D1
    E4 -- "Keys and Values" --> D3
    D6 --> LIN["Linear"] --> SM["Softmax over V words"]
```

**Three kinds of attention, same formula:**

| Where | Q from | K, V from | Can see |
|---|---|---|---|
| Encoder self-attention | input | input | the whole input |
| Decoder masked self-attention | output so far | output so far | past tokens and itself |
| Cross-attention | decoder | **encoder** | the whole input |

**Positional encoding:** attention by itself ignores order, so position information is added to each embedding.

| Option | Pro | Con |
|---|---|---|
| **Learned** | natural, simple | can't handle positions beyond those seen in training (trained to 500, given 1000: out of luck) |
| **Sine / cosine** | works for any position; nearby positions get similar vectors | fixed by design |

**Clock intuition:** the hour, minute and second hands turn at different speeds, and together they pin down an exact time. Sines and cosines of different frequencies pin down a position in the same way.

**Feed-forward network:** processes each token separately after attention has mixed them. It expands to a larger size (`d_FF`), applies a non-linear activation, then shrinks back, which lets it learn complex patterns. Most of the model's **parameters** live here. Attention = tokens *talk*; feed-forward = each token *thinks*.

**Parameters to recognise** (values from the original paper):

| Symbol | Meaning | Paper |
|---|---|---|
| `V` | vocabulary size | ~37k |
| `d_model` | embedding size | 512 |
| `N` | stacked layers | 6 |
| `h` | attention heads | 8 |
| `d_k`, `d_v` | key / value size per head | 64 |
| `d_FF` | feed-forward hidden size | 2048 |

### 7. The tricks that make it work

| Trick | Idea | Benefit |
|---|---|---|
| **Multi-head attention** | run several attentions in parallel, concatenate, project with `W_O` | each head can learn a different relation, like filters in a CNN |
| **Masking** | hide future tokens | training can process all positions at once without cheating |
| **Residual connection** | output = input + layer(input) | each layer *adjusts* its input instead of replacing it; gradients flow through deep stacks |
| **Layer norm** | keep activations on a consistent scale | faster, more stable training |
| **Dropout** | randomly switch off units in training | no over-reliance on a few features, so better generalization |
| **Label smoothing** | soften the "100% correct" target | less overconfidence, better accuracy and BLEU |

**Multi-head attention**

```mermaid
flowchart LR
    X["Embeddings"] --> H1["Head 1<br/>own W_Q, W_K, W_V"]
    X --> H2["Head 2"]
    X --> H3["Head h"]
    H1 --> C["Concatenate"]
    H2 --> C
    H3 --> C
    C --> O["Multiply by W_O"]
```

**Causal mask** (✅ can see, ❌ hidden). ❌ scores are set to −∞ so softmax gives them weight 0:

| | `[BOS]` | Un | ours | mignon |
|---|---|---|---|---|
| **`[BOS]`** | ✅ | ❌ | ❌ | ❌ |
| **Un** | ✅ | ✅ | ❌ | ❌ |
| **ours** | ✅ | ✅ | ✅ | ❌ |
| **mignon** | ✅ | ✅ | ✅ | ✅ |

**Label smoothing:** *"What a nice ___"* can end in day, class or evening, so demanding 100% "day" is too strict. Here $u(k)$ is a uniform distribution over the vocabulary:

$$
q'(k|x) = (1-\epsilon)\,\delta_{k,y} + \epsilon\,u(k)
$$

With 5 words and ε = 0.1, the target `[0, 1, 0, 0, 0]` becomes `[0.02, 0.92, 0.02, 0.02, 0.02]`.

### 8. End-to-end example

*"A cute teddy bear is reading."* → *"Un ours en peluche mignon lit."*

**Encoder, runs once:**

```mermaid
flowchart LR
    A["Tokenize<br/>add BOS, EOS"] --> B["Embedding<br/>+ position"] --> C["Self-attention<br/>× h heads"] --> D["Feed-forward"] --> E["Context-aware<br/>embeddings"]
    D -. "repeat for N layers" .-> C
```

**Decoder, runs once per output token:**

```mermaid
sequenceDiagram
    participant E as Encoder output
    participant D as Decoder
    participant S as Softmax
    D->>D: read [BOS]
    E->>D: keys and values
    D->>S: vector for the next position
    S-->>D: highest probability is "Un"
    D->>D: read [BOS] Un
    E->>D: same keys and values
    D->>S: vector for the next position
    S-->>D: "ours en peluche"
    Note over D,S: repeat until [EOS]
```

The next word here is simply the most probable one; smarter ways of picking come in later lectures. `[BOS]` is only ever an *input* to the decoder, while `[EOS]` is an *output* that says stop.

### 9. Questions asked in class

| Question | Answer |
|---|---|
| What really makes it work? | Attention and the feed-forward network. Most of the rest are tricks to learn better, plus data quality. |
| If every token sees every token, how is order known? | It isn't, until position information is added. |
| How does masking relate to softmax? | Future scores are set to −∞, and softmax turns −∞ into 0. |
| Is softmax doing the same job everywhere? | No. Inside attention it spreads weight over *tokens in the sequence*. At the end it gives probabilities over the *vocabulary*. |
| Does a multilingual tokenizer get worse at each language? | Hard to say. Sequences may get longer for one language, but shared items (e.g. acronyms) can help. |

## Check Yourself

<details><summary>Why is one-hot encoding not enough?</summary>
All different words are orthogonal, so the vectors say nothing about similarity.
</details>

<details><summary>Which two RNN problems does self-attention address?</summary>
Long-range dependencies (any two tokens connect directly) and slow sequential computation (it runs in parallel).
</details>

<details><summary>Why divide by √d_k?</summary>
The variance of dot products grows with dimension. Large scores make softmax almost one-hot, where gradients are tiny.
</details>

<details><summary>In cross-attention, where do Q, K and V come from?</summary>
Q from the decoder; K and V from the encoder output.
</details>

<details><summary>Why does the Transformer need positional encoding when an RNN doesn't?</summary>
An RNN reads in order. Attention sees all tokens at once with no built-in notion of order.
</details>

## Further Reading
- [Attention Is All You Need](https://arxiv.org/abs/1706.03762) (2017) — the Transformer
- [Bahdanau et al.](https://arxiv.org/abs/1409.0473) (2014) — the origin of attention
- [Word2vec](https://arxiv.org/abs/1301.3781) (2013) · [Subword units / BPE](https://arxiv.org/abs/1508.07909) (2015)
- [VIP Cheatsheet](https://github.com/afshinea/stanford-cme-295-transformers-large-language-models) — the course's own summary

## Related
- [Inference — The Basics](../../chapter-01/llms/05-inference.md) — what happens when a trained model is used
- [Parameters, Hyperparameters & Sampling](../../chapter-01/llms/04-parameters.md) — the learned numbers inside a model
- [Tokenization — Best Practices](../../chapter-01/llms/01-tokenization.md)
- [Embeddings — The Basics](../../chapter-01/llms/02-embeddings.md)
- [Transformers — The Basics](../../chapter-01/llms/03-transformers.md)
- [Decoding](../../chapter-01/llms/06-decoding.md) — how the next token is picked from the softmax output
