# kiln eval report

This report records pipeline outputs from a short CPU LoRA run.
It is not a claim that the adapted model is a useful tutor.

- Model: `distilgpt2`
- Adapter: `checkpoints/demo`
- Validation examples: 32
- Base validation loss: 4.54678
- Adapter validation loss: 4.163233
- Adapter minus base: -0.383547
- Decoding: max_new_tokens=48, temperature=0.0

## Side-by-side generations

### Prompt 1

Explain what a hash map is.

**Base**

```text
The hash map is a hash map that is a hash map that is a hash map that is a hash map that is a hash map that is a hash map that is a hash map that is a hash map that is a hash map that
```

**Adapter**

```text
Hash maps are a set of hash maps that are used to store the hash. The hash map is a set of hash maps that are used to store the hash. The hash map is a set of hash maps that are used to store the
```

### Prompt 2

What is the difference between a process and a thread?

**Base**

```text
The thread is a thread that is threaded in a thread that is threaded in a thread that is threaded in a thread that is threaded in a thread that is threaded in a thread that is threaded in a thread that
```

**Adapter**

```text
A process is a process that processes a thread. A thread is a thread that processes a thread. A thread is a thread that processes a thread. A thread is a thread that processes a thread. A thread is a thread that processes a
```

### Prompt 3

What is LoRA?

**Base**

```text
LoRA is a free software program that allows you to create and distribute your own custom LoRA software. LoRA is a free software program that allows you to create and distribute your own custom LoRA software. LoRA is a free software
```

**Adapter**

```text
LoRA is a simple, simple, and easy to use program. It is a simple, simple, and easy to use program. It is a simple, simple, and easy to use program. It is a simple, simple, and
```

### Prompt 4

Why mask instruction tokens during supervised fine-tuning?

**Base**

```text
The following is a response to the question:
Why mask instruction tokens during supervised fine-tuning?
### Response:
The following is a response to the question:
Why mask instruction tokens during supervised fine-tuning?
```

**Adapter**

```text
The mask instruction token is a set of tokens that are used to perform fine-tuning. The mask instruction token is a set of tokens that are used to perform fine-tuning. The mask instruction token is a set of tokens that
```

### Prompt 5

Give a short explanation of attention.

**Base**

```text
This is a question that I have been asked about for a while. I have been asked about a lot of questions about the game. I have been asked about a lot of questions about the game. I have been asked about a lot of
```

**Adapter**

```text
A short explanation of attention is a simple one. A short explanation is a simple one. A short explanation is a simple one. A short explanation is a simple one. A short explanation is a simple one. A short explanation is a simple
```

### Prompt 6

What is an HTTP health endpoint for?

**Base**

```text
HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for HTTP health endpoint for
```

**Adapter**

```text
A health endpoint is a health endpoint that records a request to a server. A health endpoint is a server that records a request to a server. A health endpoint is a server that records a request to a server. A health endpoint is a
```

### Prompt 7

Explain temperature in text generation.

**Base**

```text
The following is a sample of the following instructions:
The following instructions are provided for the following instructions:
The following instructions are provided for the following instructions:
The following instructions are provided for the following instructions:
The following instructions are
```

**Adapter**

```text
Temperature is a set of values that are stored in a set of values. The values are stored in a set of values. The values are stored in a set of values. The values are stored in a set of values. The values are
```

### Prompt 8

Why might tiny-gpt2 repeat tokens?

**Base**

```text
The answer is simple:
The answer is simple:
The answer is simple:
The answer is simple:
The answer is simple:
The answer is simple:
The answer is simple:
The answer is simple:
```

**Adapter**

```text
Small-gpt2 repeats tokens are a small-gpt2 token that can be repeated in a single row. Small-gpt2 tokens can be repeated in a single row. Small-gpt2 tokens can be repeated in
```
