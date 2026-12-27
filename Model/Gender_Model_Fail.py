import torch
import torch.nn as nn
import torch.optim as optim
import torchtext.vocab as vocab
from torchtext.data.utils import get_tokenizer
from torch.nn.utils.rnn import pad_sequence
import pandas as pd

from gender_model_data import (
    align_indices_and_labels,
    label_from_probability,
    precision_per_class,
)

# Prepare Data
data = pd.read_csv('../dataset/name_gender_dataset.csv')
names = data['Name'].tolist()
labels = data['Gender'].tolist()

# Define tokenizer
tokenizer = get_tokenizer('basic_english')

# Tokenize names
names_tokenized = [tokenizer(name) for name in names]

# Load pre-trained GloVe model
glove = vocab.GloVe(name='6B', dim=100)

# Convert tokens to indices using GloVe vocab, filtering out tokens not in the vocabulary ???
name_indices = [[glove.stoi[token] for token in tokens if token in glove.stoi] for tokens in names_tokenized]
# Drop names with no token in the GloVe vocabulary together with their
# label ('M' -> 0, 'F' -> 1). Filtering the indices first and zipping
# with the full label list afterwards would shift every label after the
# first dropped name onto the wrong row.
name_indices, filtered_labels_numeric = align_indices_and_labels(name_indices, labels)
name_indices = pad_sequence([torch.tensor(indices) for indices in name_indices], batch_first=True, padding_value=0)


# Define Model Architecture
class GenderClassifier(nn.Module):
    def __init__(self, embedding_dim, hidden_dim, output_dim):
        super(GenderClassifier, self).__init__()
        self.embedding = nn.Embedding.from_pretrained(glove.vectors)
        self.fc = nn.Linear(embedding_dim, hidden_dim)
        self.fc2 = nn.Linear(hidden_dim, output_dim)

    def forward(self, x):
        embedded = self.embedding(x)
        pooled = torch.mean(embedded, dim=1)  # Average pooling
        hidden = torch.relu(self.fc(pooled))
        output = self.fc2(hidden)
        return output


# Train the Model
input_dim = 100
hidden_dim = 64
output_dim = 1

model = GenderClassifier(input_dim, hidden_dim, output_dim)
criterion = nn.BCEWithLogitsLoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

# Create tensor from numerical labels (already aligned with name_indices)
filtered_labels = torch.tensor(filtered_labels_numeric, dtype=torch.float32)

# Train the model
for epoch in range(100):
    optimizer.zero_grad()
    outputs = model(name_indices)
    loss = criterion(outputs.squeeze(), filtered_labels)
    loss.backward()
    optimizer.step()

    if (epoch + 1) % 10 == 0:
        print(f'Epoch [{epoch + 1}/100], Loss: {loss.item():.4f}')


def predict_gender(name):
    tokens = tokenizer(name)
    indices = [glove.stoi[token] for token in tokens if token in glove.stoi]
    if not indices:
        raise ValueError(f"no token of {name!r} is in the GloVe vocabulary")
    tensor = torch.tensor(indices)
    tensor = tensor.unsqueeze(0)  # Add a batch dimension
    with torch.no_grad():
        predictions = torch.sigmoid(model(tensor))
    # 'F' is encoded as 1, so the sigmoid output is P(female)
    return label_from_probability(predictions.item())

# Precision per class (the old counters mixed up FP and FN and
# actually returned per-class recall)
def calculate_precision(model, names_indices, labels):
    with torch.no_grad():
        outputs = model(names_indices)

    # Convert raw predictions to binary predictions (0 or 1)
    binary_predictions = (torch.sigmoid(outputs) >= 0.5).reshape(-1).int()

    return precision_per_class(
        [int(prediction) for prediction in binary_predictions],
        [int(label) for label in labels],
    )

while True:
    name = input("Enter your name: ")
    res = predict_gender(name)
    print("Your gender is: " + res)
