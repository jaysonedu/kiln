# kiln eval report

This report records pipeline outputs from a short CPU LoRA run.
It is not a claim that the adapted model is a useful tutor.

- Model: `distilgpt2`
- Adapter: `checkpoints/demo`
- Validation examples: 32
- Base validation loss: 4.54678
- Adapter validation loss: 4.163233
- Adapter minus base: -0.383547
- Decoding: max_new_tokens=48, temperature=0.0, top_p=1.0, repetition_penalty=1.2, stop='### Instruction:', '\n\n'

## Generation metrics

Whitespace-token scores averaged over the prompt suite. Distinct-n is unique n-grams divided by n-gram count. Repetition rate is the share of tokens that already appeared earlier in the same completion.

| Variant | Distinct-1 | Distinct-2 | Repetition rate | Mean length |
| --- | ---: | ---: | ---: | ---: |
| Base | 0.9813 | 1.0000 | 0.0187 | 38.0000 |
| Adapter | 0.9720 | 1.0000 | 0.0280 | 40.0000 |

## Side-by-side generations

### Prompt 1

Explain what a hash map is.

**Base**

```text
The following code snippet shows the output of an instruction in this example, which can be found here . The first line contains two lines that are used to generate and store information about how many hashes you want for each block (the number one).
```

distinct-1=0.977778, distinct-2=1.0, repetition=0.022222, length=45

**Adapter**

```text
Hash maps are the result of an algorithm that uses hashes to store and retrieve data from multiple nodes, or for each node in its chain (e-mail). The hashing algorithms can be used as well as other types of records such like user
```

distinct-1=0.953488, distinct-2=1.0, repetition=0.046512, length=43

### Prompt 2

What is the difference between a process and a thread?

**Base**

```text
The main reason for this question was that it's not clear what exactly you're doing. The answer to these questions has been simple, but I think there are some important differences in how we handle threads (and why they should be). For
```

distinct-1=0.97619, distinct-2=1.0, repetition=0.02381, length=42

**Adapter**

```text
A program can be run in parallel, but it has to wait for an update. A worker waits until its next iteration of that work gets done or something changes when another processes are running on different threads (e-mailing messages from other
```

distinct-1=0.97619, distinct-2=1.0, repetition=0.02381, length=42

### Prompt 3

What is LoRA?

**Base**

```text
LoRA was created by the following people. They are not affiliated with any of these organizations, and they do not have a position in this organization or its management team at all (or even if it exists). The purpose for their work is
```

distinct-1=0.976744, distinct-2=1.0, repetition=0.023256, length=43

**Adapter**

```text
LoR uses a simple loop to store the input and output. It stores all of its inputs, but only one value can be sent back into memory for later processing or execution (e-mailing). The default rule in this case is
```

distinct-1=1.0, distinct-2=1.0, repetition=0.0, length=40

### Prompt 4

Why mask instruction tokens during supervised fine-tuning?

**Base**

```text
The following is a response to the question, "How do you know that your program has been optimized for this purpose?" The answer may be simple. You can see in Figure 1 below how it performs on an embedded machine (see figure 2
```

distinct-1=0.976744, distinct-2=1.0, repetition=0.023256, length=43

**Adapter**

```text
The default rule is a simple, non-parametric algorithm that can be used to predict the number of errors. The more error it causes, and less time spent on learning new features or improving performance in parallel. It also makes sense to
```

distinct-1=0.95122, distinct-2=1.0, repetition=0.04878, length=41

### Prompt 5

Give a short explanation of attention.

**Base**

```text
This is an example that I have used to make some very interesting comments on the topic, but it's not as clear what exactly this means for me in terms (or how much more) than others here and there are other things you can
```

distinct-1=1.0, distinct-2=1.0, repetition=0.0, length=44

**Adapter**

```text
A brief description is the most important thing to remember when you're trying something, and it's not always clear what your goal was or how much time spent on that task might have been wasted in other tasks (e-mailing an email
```

distinct-1=1.0, distinct-2=1.0, repetition=0.0, length=41

### Prompt 6

What is an HTTP health endpoint for?

**Base**

```text
HTTP Health Server (http://www.hcp-healthserver) - http:/home/HCP_HealthServer(https://www,example.com/user/pauls/) and the following URL to get a response from
```

distinct-1=1.0, distinct-2=1.0, repetition=0.0, length=15

**Adapter**

```text
A Health-Endpoint server provides a state of the request. The client sends it to its endpoints, and then waits until that point has been updated or changed in order to receive new data from another service provider (e2p).
```

distinct-1=0.973684, distinct-2=1.0, repetition=0.026316, length=38

### Prompt 7

Explain temperature in text generation.

**Base**

```text
The following is a sample of the code that was used to generate this instruction, which can be found here . The instructions are for an example program (see below).
```

distinct-1=0.966667, distinct-2=1.0, repetition=0.033333, length=30

**Adapter**

```text
Temperature is a set of values that are stored on the page, and can be changed by changing its value to an integer or more than one at a time (e-mailing it with "time" instead of using another). The default
```

distinct-1=0.95, distinct-2=1.0, repetition=0.05, length=40

### Prompt 8

Why might tiny-gpt2 repeat tokens?

**Base**

```text
The answer is simple. The first step in this tutorial will be to create a small token that can hold up the same amount of memory as an existing one, and then use it for any other purpose (e.-a) or even just
```

distinct-1=0.97619, distinct-2=1.0, repetition=0.02381, length=42

**Adapter**

```text
Small-gps is a simple, fast way to store and retrieve data. It's easy to use for small-gpp files or large-gpgs in the long run because it can be easily read by multiple nodes without having
```

distinct-1=0.971429, distinct-2=1.0, repetition=0.028571, length=35
