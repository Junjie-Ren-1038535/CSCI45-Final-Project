
def format_prompt(question, context=""):

    question = question.strip()
    context = context.strip()

    if not question:
        raise ValueError("Question cannot be empty")

    if context:
        return (
            f"Context: {context}\n\n"
            f"Question: {question}\n"
            "Answer:"
        )

    return (
        f"Question: {question}\n"
        "Answer:"
    )


def normalize_text(text):

    if not isinstance(text, str):
        return ""

    return text.replace(
        "\r\n", "\n"
    ).replace(
        "\r", "\n"
    ).strip()
