"""The rows of FlashRAG's release (RUC-NLPIR/FlashRAG_datasets) as queries."""


def query_record(row: dict) -> dict:
    """A release row as a query line: ``{"id", "text", "answer",
    "answer_aliases"?}``; ``answer`` is the first of its
    ``golden_answers``, ``answer_aliases`` the others (only a query with
    several)."""
    answers = [str(a) for a in row.get("golden_answers") or [] if str(a).strip()]
    record = {"id": str(row["id"]), "text": row["question"], "answer": answers[0] if answers else ""}
    aliases = [a for a in dict.fromkeys(answers[1:]) if a != record["answer"]]
    if aliases:
        record["answer_aliases"] = aliases
    return record
