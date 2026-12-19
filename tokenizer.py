from pathlib import Path

text = Path("data/input.txt").read_text(encoding="utf-8")

print("Length of dataset:", len(text))
print("\nFirst 200 characters:")
print(text[:200])
# -------------------------------------------------------------

# find every unique character in our dataset.
chars =  sorted(list(set(text))) #set(text) finds every unique character, removing duplicates.

# Count how many unique characters are there.
vocab_size = len(chars)

print (chars)
print("Vocabulary size:", vocab_size)
print("Characters:", "".join(chars))

# String too integer 
stoi = {ch: i for i, ch in enumerate(chars)}
# Integer to string
itos =  {i: ch for i, ch in enumerate(chars)}
#These two above are two python dictionaries 
# We need both because our GPT model needs to convert text into numbers for processing, and later convert generated numbers back into readable text.
#----------------------------------------------------------------

def encode(s): # encode() coverts a string into a list of integer tokens
    return[stoi[ch] for ch in s]
def decode (tokens): # decode() reconstructs the original string
    return "".join(itos[i] for i in tokens)

# Test our tokenizer 
message = "Hello GPT"

encoded = encode(message)
decoded = decode(encoded)

print("Original:", message)
print("Encoded:", encoded)
print("Decoded:",decoded)

assert decoded == message
print ("tokenizer test passed")

# KEEP IN MIND - Token IDs are not the same thing as embeddings.
# For example, token ID 42 is just an identifier. An embedding might represent that token using a vector containing 128 learned numbers.
#---------------------------------------------------------------------------------

import torch

encoded_text = encode(text) # Encode the entire Shakespear dataset.
data = torch.tensor(encoded_text, dtype=torch.long) # Covert the list into a PyTorch tensor.
# dtype=torch.long specifies a 64-bit integer tensor. 

print("Tensor shape:", data.shape, "Datatype:", data.dtype)
print("First 20 tokens:", data[:20])
# Result - First 20 tokens: tensor([18, 47, 56, ...]) -> The shape tells us that we have a one-dimensional tensor containing approximately 1.1 million token IDs.
#---------------------------------------------------------------------------------

# Now we split the dataset into training and validation sets 

# Use 90% of the data for training.
n = int(0.9 * len(data))

train_data = data[:n] # 0 to n-1
val_data = data[n:] # n to end

print("Training tokens:", len(train_data))
print("Validation token:", len(val_data))
# Training data: Used to update the model's parameters through gradient descent.
# Validation data: Used to monitor how well the model generalizes and to help us choose hyperparameters.
# Test data: Ideally kept completely separate until the final evaluation.

# GPT predicts the next token using the tokens that came before it.
# But it cannot necessarily look at an unlimited amount of preceding text.
# This is where block_size comes in.

# --------------------------------------------------------------------
block_size = 8 # The model will only look at the previous 8 tokens to predict the next one.

#Take the first 9 tokens from the training data
x = train_data[:block_size + 1] # 0 to 8

print("First 9 tokens:", x)

for t in range(block_size):
    context = x[:t +1] # 0 to t
    target = x[t + 1]

    print(f"Input: {context.tolist()} -> target: {target.item()}")

print("\nDecoded training examples:")

for t in range(block_size):
    context = x[:t+1]
    target = x[t+1]

    print(
        f"Context: {decode(context.tolist())!r}"
        f" -> Next: {decode([target.item()])!r}"
    )
    # !r formatting makes spaces and newline characters visible in the output.
# -------------------------------------------------------------------------------------

# Until now, we've been examining one sequence at a time. But when training neural networks, we generally want to process multiple sequences together.
# This is what "batch" is.

batch_size = 4 # Number of sequences processed in parallel.
block_size = 8 # Maximum context length for predictions.
# This means we take four independent sequences, each containing eight input tokens.
# shape = {4,8}

# The key idea: x (input) and y(output) have the same shape, but y is shifted forward by one token.
# eg: x = [1,2,3,4,5,6,7,8] -> y = [2,3,4,5,6,7,8,9]

# Mini batch prep
torch.manual_seed(1337) # Set a random seed for reproducibility.

batch_size = 4
block_size = 8

def get_batch(split):
    # Choose our training/validation data
    source = train_data if split == "train" else val_data

    # Randomly select 4 starting indices
    ix = torch.randint(
        len(source) -block_size,
        (batch_size,)
    )

    # Build the input sequences
    xb = torch.stack([
        source[i:i + block_size] for i in ix # For example, if i = 100, it selects positions 100 through 107.
    ])

    # Build the next-token targets
    yb = torch.stack([
        source[i + 1:i + block_size + 1] for i in ix # This selects the corresponding targets, from positions 101 through 108.
    ])

    # torch.stack() combines the four sequences into one two-dimensional tensor. You can think of it as stacking four rows into a matrix.

    return xb, yb

xb, yb = get_batch("train")

print("input shape:", xb.shape)
print("Target shape:", yb.shape)
print("Input:\n", xb)
print("Target:\n", yb)

print ("\nDecoded first batch:")
for b in range (batch_size):
    print(f"\nSequence {b+1}")
    print("Input:", repr(decode(xb[b].tolist())))
    print("Target:", repr(decode(yb[b].tolist())))

# --------------------------------------------------------------------------------------------

# Now we move from preparing data to building a neural network that makes prediction
# First model - Bigram Language Model

# Bigram model predicts the next token using only the current token.

import torch.nn as nn
from torch.nn import functional as F

# Step: Our first language model

class BigramLanguageModel(nn.Module): # nn.Module is PyTorch's base class for building neural network.
    
    def __init__(self, vocab_size): #__init__() initializes the model and creates its trainable parameters.
        super().__init__()

        self.token_embedding_table = nn.Embedding( # Since our vocabulary contains 65 characters, this creates a trainable lookup table with shape (65, 65)
            vocab_size,vocab_size
        )
    
    def forward(self, idx, targets=None): 
    # This defines how the model processes an input tensor and calculates its predictions and when targets are provided, the loss.
        # idx has shape (B, T) # contains the integer IDs of the input characters.
        # PyTorch automatically passes xb into the model's forward() method as idx.
        logits = self.token_embedding_table(idx)

        # logits has shape (B, T, C)
        if targets is None:
            loss = None
        else:
            B, T, C = logits.shape

            logits = logits.shape
            targets = targets.view(B * T)

            loss = F.cross_entropy(logits, targets)

        return logits, loss

