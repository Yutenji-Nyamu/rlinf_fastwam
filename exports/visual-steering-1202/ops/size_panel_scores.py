"""Report repeated baseline noise separately from checkpoint selection."""


def grouped_scores(rows):
    by_model = {}
    for row in rows:
        by_model.setdefault(row["model"], []).append(row)
    scores = {}
    for model, group in by_model.items():
        if model == "base":
            scores[model] = dict(success=group[0]["success"],n=group[0]["n"],rate=group[0]["success"]/group[0]["n"])
        elif len(group) == 3:
            maximum = max(r["success"] for r in group)
            scores[model] = dict(checkpoints={r["step"]: r["success"] for r in group},
                                 best_steps=[r["step"] for r in group if r["success"] == maximum],
                                 best_rate=maximum / group[0]["n"])
    return scores
