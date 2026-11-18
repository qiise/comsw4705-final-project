
def switching_statistics(tags):
    """Count only original adjacent en/es boundaries; excluded labels break adjacency.

    No eligible boundaries => SPF None, not zero. The projected SPF is a
    sensitivity measure that removes excluded labels and can invent adjacency.
    Monolingual means *observed reliable labels* contain one language only.
    """
    tags = list(tags)
    reliable = [tag for tag in tags if tag in {"en", "es"}]
    pairs = [(a, b) for a, b in zip(tags, tags[1:])
             if a in {"en", "es"} and b in {"en", "es"}]
    switches = sum(a != b for a, b in pairs)
    projected = sum(a != b for a, b in zip(reliable, reliable[1:]))
    return {
        "switch_count": switches,
        "eligible_boundary_count": len(pairs),
        "spf": switches / len(pairs) if pairs else None,
        "english_word_count": tags.count("en"),
        "spanish_word_count": tags.count("es"),
        "token_count": len(tags),
        "reliable_word_count": len(reliable),
        "reliable_fraction": len(reliable) / len(tags) if tags else 0.0,
        "excluded_token_count": len(tags) - len(reliable),
        "monolingual_observed": len(set(reliable)) == 1,
        "insufficient_reliable_labels": not pairs,
        "projected_switch_count": projected,
        "projected_eligible_boundary_count": max(0, len(reliable) - 1),
        "projected_spf": projected / (len(reliable) - 1) if len(reliable) > 1 else None,
    }


def calculate_spf(tags):
    """
    Calculate Switch Point Fraction (SPF).

    Args:
        tags: List of token language labels.
              Example: ["en", "en", "es", "es"]

    Returns:
        Fraction of eligible adjacent English/Spanish boundaries that switch.
        Special/unknown labels break adjacency. None if no eligible boundaries.
    """
    return switching_statistics(tags)["spf"]


if __name__ == "__main__":
    examples = [
        ["en", "en", "en", "es", "es"],
        ["en", "es", "en", "es"],
        ["es", "es", "es", "es"]
    ]

    for tags in examples:
        print(tags, "-> SPF:", calculate_spf(tags))

    assert calculate_spf(["en", "en", "es"]) == 0.5
    assert calculate_spf(["en", "es", "en"]) == 1.0
    assert calculate_spf(["es", "es", "es"]) == 0.0

    print("All tests passed!")
