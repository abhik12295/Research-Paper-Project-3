class CARPPlanner:
    """
    CARP-RAG v3:
    Budget-aware compute planner.

    It first estimates query complexity, selects an initial k,
    then adjusts k based on a latency budget.
    """

    def __init__(self, latency_budget_sec: float = 0.040):
        self.latency_budget_sec = latency_budget_sec

        # Conservative estimated total latency by k.
        # You can tune these from your observed results.
        self.estimated_total_latency = {
            3: 0.0347,
            5: 0.0360,
            10: 0.0374,
            20: 0.0377,
        }

    def estimate_complexity(self, question: str) -> str:
        q = question.lower()
        words = q.split()
        word_count = len(words)

        comparison_terms = [
            "compare", "difference", "versus", "vs", "better", "worse",
            "higher", "lower", "increase", "decrease"
        ]

        multi_hop_terms = [
            "why", "how", "explain", "relationship", "cause", "reason",
            "impact", "effect", "influence"
        ]

        numerical_terms = [
            "how many", "how much", "percentage", "percent", "ratio",
            "average", "total", "sum", "growth", "decline"
        ]

        complexity_score = 0

        if word_count >= 12:
            complexity_score += 1

        if any(term in q for term in comparison_terms):
            complexity_score += 1

        if any(term in q for term in multi_hop_terms):
            complexity_score += 1

        if any(term in q for term in numerical_terms):
            complexity_score += 1

        if complexity_score == 0:
            return "low"
        elif complexity_score <= 2:
            return "medium"
        else:
            return "high"

    def select_k_by_complexity(self, complexity: str) -> int:
        if complexity == "low":
            return 3
        elif complexity == "medium":
            return 5
        else:
            return 10

    def apply_latency_budget(self, selected_k: int) -> int:
        """
        Downgrade k if estimated latency exceeds the budget.
        """
        k_order = [3, 5, 10, 20]

        if selected_k not in k_order:
            return 5

        current_k = selected_k

        while (
            self.estimated_total_latency.get(current_k, 999) > self.latency_budget_sec
            and current_k > 3
        ):
            current_index = k_order.index(current_k)
            current_k = k_order[current_index - 1]

        return current_k

    def select_k(self, complexity: str) -> int:
        initial_k = self.select_k_by_complexity(complexity)
        budgeted_k = self.apply_latency_budget(initial_k)
        return budgeted_k