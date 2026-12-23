"""Single-layer LSTM classifier with padding-aware final hidden states."""
import torch
from torch import nn
from torch.nn.utils.rnn import pack_padded_sequence


class TopicLSTM(nn.Module):
    def __init__(self, vocabulary_size, embedding_dim=128, hidden_dim=128, dropout=0.3, num_classes=4):
        super().__init__()
        self.embedding = nn.Embedding(vocabulary_size, embedding_dim, padding_idx=0)
        self.lstm = nn.LSTM(embedding_dim, hidden_dim, batch_first=True)
        self.dropout = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)

    def forward(self, input_ids, lengths):
        embedded = self.embedding(input_ids)
        packed = pack_padded_sequence(embedded, lengths.cpu(), batch_first=True, enforce_sorted=False)
        _, (hidden, _) = self.lstm(packed)
        return self.classifier(self.dropout(hidden[-1]))
