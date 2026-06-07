"""Elo rating calculation engine for visual blind A/B preference testing."""


class EloRatingEngine:
    """Calculates and updates Elo ratings based on pairwise comparison outcomes."""

    def __init__(self, default_rating: float = 1000.0, k_factor: float = 32.0) -> None:
        """Initializes the EloRatingEngine.

        Args:
            default_rating: Starting rating for new models.
            k_factor: The K-factor controlling rating adjustment speed.
        """
        self.default_rating = default_rating
        self.k_factor = k_factor
        self.ratings: dict[str, float] = {}

    def get_rating(self, model_name: str) -> float:
        """Gets the rating of a model, initializing it to default if not present.

        Args:
            model_name: Name of the model.

        Returns:
            The current Elo rating.
        """
        if model_name not in self.ratings:
            self.ratings[model_name] = self.default_rating
        return self.ratings[model_name]

    def expected_score(self, rating_a: float, rating_b: float) -> float:
        """Computes expected score probability for Model A against Model B.

        Formula: E_A = 1 / (1 + 10^((R_B - R_A) / 400))

        Args:
            rating_a: Rating of Model A.
            rating_b: Rating of Model B.

        Returns:
            Expected win probability of Model A.
        """
        return 1.0 / (1.0 + 10.0 ** ((rating_b - rating_a) / 400.0))

    def update_ratings(self, model_a: str, model_b: str, outcome: str) -> tuple[float, float]:
        """Updates ratings of Model A and Model B based on test outcome.

        Args:
            model_a: Name of Model A.
            model_b: Name of Model B.
            outcome: Match outcome. Options:
                - 'A_wins': Model A won.
                - 'B_wins': Model B won.
                - 'tie': Tie.

        Returns:
            Tuple of new ratings (rating_a, rating_b).
        """
        r_a = self.get_rating(model_a)
        r_b = self.get_rating(model_b)

        # Expected scores
        e_a = self.expected_score(r_a, r_b)
        e_b = self.expected_score(r_b, r_a)

        # Actual scores
        if outcome == "A_wins":
            s_a, s_b = 1.0, 0.0
        elif outcome == "B_wins":
            s_a, s_b = 0.0, 1.0
        elif outcome == "tie":
            s_a, s_b = 0.5, 0.5
        else:
            raise ValueError(f"Invalid outcome: {outcome}. Expected 'A_wins', 'B_wins', or 'tie'.")

        # Update ratings
        self.ratings[model_a] = r_a + self.k_factor * (s_a - e_a)
        self.ratings[model_b] = r_b + self.k_factor * (s_b - e_b)

        return self.ratings[model_a], self.ratings[model_b]
