"""Readability score for a single question.

Usage:
    python question_readability.py "Your question here?"
    python question_readability.py            # prompts for a question

As a library:
    from question_readability import readability
    readability("Your question here?")
"""

import sys

import textstat


def _ease_label(score: float) -> str:
    """Map a Flesch Reading Ease score to its standard difficulty band."""
    if score >= 90:
        return "Very easy"
    if score >= 80:
        return "Easy"
    if score >= 70:
        return "Fairly easy"
    if score >= 60:
        return "Standard"
    if score >= 50:
        return "Fairly difficult"
    if score >= 30:
        return "Difficult"
    return "Very confusing"


def readability(question: str) -> dict:
    """Return readability metrics for one question."""
    question = question.strip()
    if not question:
        raise ValueError("Question is empty.")

    ease = textstat.flesch_reading_ease(question)
    return {
        "flesch_reading_ease": round(ease, 1),   # main score: higher = easier
        "level": _ease_label(ease),
        "grade_level": round(textstat.flesch_kincaid_grade(question), 1),
        "dale_chall": round(textstat.dale_chall_readability_score(question), 2),
        "difficult_words": textstat.difficult_words(question),
        "word_count": textstat.lexicon_count(question),
    }


def main() -> None:
    question = " ".join(sys.argv[1:]) or input("Enter a question: ")
    result = readability(question)

    print(f"\nQuestion: {question.strip()}\n")
    print(f"Readability score (Flesch Reading Ease): {result['flesch_reading_ease']}"
          f"  ->  {result['level']}")
    print(f"US grade level (Flesch-Kincaid):         {result['grade_level']}")
    print(f"Dale-Chall score:                        {result['dale_chall']}")
    print(f"Difficult words:                         {result['difficult_words']}"
          f" of {result['word_count']}")


if __name__ == "__main__":
    main()