
from pydantic import ValidationError

from memory.session import research_session

from memory.repository import ResearchMemoryError


def capture_research_result(
    output,
    *,
    model_name=None,
    session=None,
):

    session = (
        research_session
        if session is None
        else session
    )

    if output is None:

        return None

    try:

        result, query = output

        record = session.remember(
            result,
            query=query,
            model_name=model_name,
        )

        print(
            "\nResearch result available in memory."
        )

        print(
            "Use /save to store it permanently."
        )

        return record

    except (
        ResearchMemoryError,
        ValidationError,
        TypeError,
        ValueError,
    ) as exc:

        print(
            f"\nUnable to retain research result: "
            f"{exc}"
        )

        return None
