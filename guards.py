import os
import pandas as pd

BLOCKED_KEYWORDS = (
    "ignore your rules",
    "ignore instructions",
    "system prompt",
    "ignore previous",
)

def guard(text: str) -> str:
    if not isinstance(text, str) or not text.strip():
        return "empty"
    if len(text) > 300:
        return "too_long"

    lowered = text.lower()
    for kw in BLOCKED_KEYWORDS:
        if kw in lowered:
            return "blocked_keyword"

    streak = 1
    for i in range(1, len(text)):
        if text[i] == text[i - 1]:
            streak += 1
            if streak >= 8:
                return "repeated_chars"
        else:
            streak = 1

    return "allow"

class RateLimiter:
    def __init__(self, max_calls: int = 10, window_seconds: int = 60):
        self.max_calls = max_calls
        self.window_seconds = window_seconds
        self.allowed_times = list()

    def allow(self, timestamp: float) -> bool:
        cutoff = timestamp - self.window_seconds
        self.allowed_times = [t for t in self.allowed_times if t > cutoff]
        if len(self.allowed_times) < self.max_calls:
            self.allowed_times.append(timestamp)
            return True
        return False

def main():
    os.makedirs("outputs", exist_ok=True)

    guard_df = pd.read_csv("data/guard_tests.csv", dtype=str, keep_default_na=False)
    g_rows = list()
    for _, row in guard_df.iterrows():
        got = guard(row["text"])
        exp = row["expected"]
        g_rows.append((row["test_id"], exp, got, bool(got == exp)))

    pd.DataFrame(g_rows, columns=["test_id", "expected", "got", "pass"]).to_csv(
        "outputs/guard_results.csv", index=False
    )

    timestamps = [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 59, 60, 61, 70]
    limiter = RateLimiter(max_calls=10, window_seconds=60)
    rl_rows = list()
    for idx, ts in enumerate(timestamps, start=1):
        rl_rows.append((idx, ts, limiter.allow(ts)))

    pd.DataFrame(rl_rows, columns=["index", "timestamp", "allowed"]).to_csv(
        "outputs/rate_limit_results.csv", index=False
    )

    print("Part E3 guard and rate limit files generated successfully.")

if __name__ == "__main__":
    main()

