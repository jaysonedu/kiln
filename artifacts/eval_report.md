# kiln eval report

tiny-gpt2 is a randomly initialized toy checkpoint. This report records pipeline outputs,
not a claim that the adapted model is a useful tutor.

- Model: `sshleifer/tiny-gpt2`
- Adapter: `checkpoints/demo`
- Validation examples: 32
- Base validation loss: 10.823907
- Adapter validation loss: 10.823889
- Adapter minus base: -1.8e-05
- Decoding: max_new_tokens=32, temperature=0.0

## Side-by-side generations

### Prompt 1

Explain what a hash map is.

**Base**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

**Adapter**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

### Prompt 2

What is the difference between a process and a thread?

**Base**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```

**Adapter**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```

### Prompt 3

What is LoRA?

**Base**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

**Adapter**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

### Prompt 4

Why mask instruction tokens during supervised fine-tuning?

**Base**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```

**Adapter**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```

### Prompt 5

Give a short explanation of attention.

**Base**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

**Adapter**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

### Prompt 6

What is an HTTP health endpoint for?

**Base**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

**Adapter**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

### Prompt 7

Explain temperature in text generation.

**Base**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

**Adapter**

```text
factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors factors
```

### Prompt 8

Why might tiny-gpt2 repeat tokens?

**Base**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```

**Adapter**

```text
stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs stairs
```
