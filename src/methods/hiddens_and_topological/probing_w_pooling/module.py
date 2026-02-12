import torch  # noqa: D100
import torch.nn as nn


class HiddenAndTopLinearProbeModule(nn.Module):
    """Pytorch model implementation of linear probing with pooling method for hallucination detection."""

    def __init__(
        self,
        embedding_dim: int = 4096,
        # top_features_dim: int = 0,
        top_features_dim: int = 960,
        num_labels: int = 2,
    ) -> None:
        """Initialize parent, linear layer, and query matrix."""
        super().__init__()

        self.embedding_dim = embedding_dim
        self.top_features_dim = top_features_dim
        self.num_labels = num_labels

        # Initialize the query matrix as a trainable parameter
        self.query = nn.Parameter(torch.empty(1, 1, self.embedding_dim))
        nn.init.xavier_uniform_(self.query)  # Xavier initialization

        # Classifier layer for final prediction
        self.classifier = nn.Linear(
            self.embedding_dim + self.top_features_dim, self.num_labels
        )

    def forward(self, hidden, topological_features, attention_mask=None):  # noqa: D102
        hidden = hidden.float()
        # logger.debug(f'hidden: {hidden.shape}, top_fts: {topological_features.shape}')
        attention_scores = torch.matmul(hidden, self.query.transpose(-1, -2)).squeeze(
            -1
        )  # (batch_size, seq_length)

        if attention_mask is not None:
            attention_scores = attention_scores.masked_fill(
                attention_mask == 0, -1e9
            )  # Numerical stability

        attention_weights = torch.nn.functional.softmax(
            attention_scores, dim=-1
        )  # (batch_size, seq_length)

        context_vector = torch.sum(
            hidden * attention_weights.unsqueeze(-1), dim=1
        )  # (batch_size, hidden_size)

        # Ensure topological_features is a float tensor
        topological_features = topological_features.float()

        # Concatenate context_vector and topological_features along the feature dimension (dim=1)
        concatenated_vector = torch.cat(
            (context_vector, topological_features), dim=1
        )  # (batch_size, hidden_size + top_ft_dim)

        logits = self.classifier(concatenated_vector)
        # logits = self.classifier(context_vector)

        return logits
