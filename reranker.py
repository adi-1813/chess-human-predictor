import torch
import torch.nn as nn
import chess


class HumanMoveReranker(nn.Module):
    """
    Takes Maia-3's base logit for each candidate move plus contextual features
    (clock, Elo, Stockfish sharpness, tactical flags) and outputs a refined
    human move probability distribution.
    """
    def __init__(self, feature_dim: int = 8, hidden_dim: int = 64):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(feature_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.GELU(),
            nn.Dropout(0.1),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, 1),  # Residual adjustment to Maia's logit
        )

    def forward(self, maia_logits: torch.Tensor, features: torch.Tensor) -> torch.Tensor:
        """
        maia_logits: [batch_size, num_candidates]
        features:    [batch_size, num_candidates, feature_dim]
        """
        delta = self.net(features).squeeze(-1)
        return maia_logits + delta


def extract_move_features(
    board: chess.Board,
    move: chess.Move,
    maia_prob: float,
    self_elo: int,
    oppo_elo: int,
    clock_sec: float,
    sharpness_cp: float,
    sf_cp_loss: float,
) -> list[float]:
    """Builds the 8-element normalized feature vector for a single candidate move."""
    return [
        maia_prob,
        (self_elo - 1500.0) / 500.0,
        (self_elo - oppo_elo) / 400.0,
        min(clock_sec, 600.0) / 600.0,         # Normalized remaining clock
        min(sharpness_cp, 500.0) / 500.0,      # Position forcingness
        min(max(sf_cp_loss, 0.0), 500.0) / 500.0,  # How much of a blunder this move is
        1.0 if board.is_capture(move) else 0.0,
        1.0 if board.gives_check(move) else 0.0,
    ]