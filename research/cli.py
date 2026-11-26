
from pydantic import ValidationError

from research.schemas import ResearchSearchRequest

from research.search import (
    AcademicSearchEngine,
    AcademicSearchError,
)

from research.client import ResearchClientError

from research.deduplication import DeduplicationError

from research.config import (
    DEFAULT_SEARCH_RESULTS,
    MAX_SEARCH_RESULTS,
)


# =========================================
# SHARED RESEARCH SESSION
# =========================================

_shared_engine = None


def get_research_engine():

    global _shared_engine

    if _shared_engine is None:

        _shared_engine = AcademicSearchEngine()

    return _shared_engine


# =========================================
# SAFE TERMINAL TEXT
# =========================================

def safe_text(value):

    if value is None:

        return "Not available"

    return "".join(
        character
        for character in str(value)
        if character.isprintable()
        or character in "\n\t"
    )


# =========================================
# SOURCE DISPLAY
# =========================================

def display_source(source, rank):

    print("\n" + "-" * 70)

    print(f"SOURCE {rank}")

    print("-" * 70)

    print(f"\nTitle: {safe_text(source.title)}")

    print(f"Provider: {source.provider}")

    print(
        f"Type: "
        f"{source.source_type.replace('_', ' ')}"
    )

    if source.authors:

        names = [
            safe_text(author.name)
            for author in source.authors[:5]
        ]

        author_text = ", ".join(names)

        if len(source.authors) > 5:

            author_text += (
                f" and {len(source.authors) - 5} others"
            )

        print(f"Authors: {author_text}")

    else:

        print("Authors: Not available")

    print(
        f"Publication date: "
        f"{safe_text(source.publication_date)}"
    )

    print(f"Venue: {safe_text(source.venue)}")

    print(f"DOI: {safe_text(source.doi)}")

    print(f"arXiv ID: {safe_text(source.arxiv_id)}")

    print(
        f"Citation count: "
        f"{safe_text(source.citation_count)}"
    )

    if source.categories:

        print(
            "Categories: "
            + ", ".join(
                safe_text(category)
                for category in source.categories
            )
        )

    print(f"Source URL: {safe_text(source.url)}")

    if source.pdf_url:

        print(
            f"PDF URL: "
            f"{safe_text(source.pdf_url)}"
        )

    print(f"\nSource ID: {source.source_id}")

    print(
        f"Retrieved at: "
        f"{safe_text(source.retrieved_at)}"
    )

    print("\nABSTRACT")

    if source.abstract:

        abstract = safe_text(source.abstract)

        print(abstract[:1200])

        if len(abstract) > 1200:

            print("[Abstract preview truncated]")

    else:

        print("Abstract not supplied by the provider.")

    print(
        "\nPeer-review status: "
        "Not independently established"
    )


# =========================================
# PROVIDER DIAGNOSTICS
# =========================================

def display_provider_results(response):

    print("\n" + "=" * 70)

    print("PROVIDER EXECUTION SUMMARY")

    print("=" * 70)

    for result in response.provider_results:

        print(f"\nProvider: {result.provider}")

        print(f"Status: {result.status}")

        print(
            f"Retrieved sources: "
            f"{result.retrieved_count}"
        )

        print(
            f"Duration: "
            f"{result.duration_seconds:.4f} seconds"
        )

        if result.error:

            print(
                f"Error: "
                f"{safe_text(result.error)}"
            )

        for warning in result.warnings[:5]:

            print(
                f"Warning: "
                f"{safe_text(warning)}"
            )


# =========================================
# SEARCH RESPONSE DISPLAY
# =========================================

def display_academic_results(response):

    print("\n" + "=" * 70)

    print("ATLAS AI - ACADEMIC RESEARCH RESULTS")

    print("=" * 70)

    print(f"\nQuery: {safe_text(response.query)}")

    print(f"Search status: {response.status}")

    print(
        f"Unique sources: "
        f"{response.total_sources}"
    )

    print(
        f"Duplicates removed: "
        f"{response.duplicates_removed}"
    )

    if not response.sources:

        if response.status == "failed":

            print(
                "\nAll selected research providers failed."
            )

        else:

            print("\nNo matching sources were retrieved.")

    for rank, source in enumerate(
        response.sources,
        start=1,
    ):

        display_source(source, rank)

    display_provider_results(response)

    print("\n" + "=" * 70)

    print("RESEARCH SEARCH METRICS")

    print("=" * 70)

    print(
        f"\nTotal duration: "
        f"{response.duration_seconds:.4f} seconds"
    )

    print(
        f"Unique academic sources: "
        f"{response.total_sources}"
    )

    print("LLM inference: Not required")

    print("Automatic PDF downloads: Disabled")

    print("Independent factual verification: No")

    print("\nLIMITATIONS")

    print(
        "- Retrieved metadata and abstracts "
        "are not independently fact-checked."
    )

    print(
        "- Citation counts do not establish "
        "research quality."
    )

    print(
        "- Provider result order is not a unified "
        "scientific relevance ranking."
    )

    print(
        "- Full research papers have not been "
        "downloaded or analysed."
    )

    print("=" * 70)


# =========================================
# INTERACTIVE ACADEMIC SEARCH
# =========================================

def handle_paper_search(engine=None):

    print("\n" + "=" * 70)

    print("ATLAS AI - EXTERNAL ACADEMIC RESEARCH")

    print("=" * 70)

    try:

        query = input(
            "\nEnter research query "
            "(Enter to cancel): "
        ).strip()

        if not query:

            print("\nAcademic search cancelled.")

            return

        print("\nSELECT RESEARCH PROVIDERS")

        print("1. arXiv and Crossref")

        print("2. arXiv only")

        print("3. Crossref only")

        choice = input(
            "\nSelect provider [1]: "
        ).strip() or "1"

        options = {
            "1": ["arxiv", "crossref"],
            "2": ["arxiv"],
            "3": ["crossref"],
        }

        if choice not in options:

            print("\nInvalid provider selection.")

            return

        raw_limit = input(
            f"\nResults per provider "
            f"[{DEFAULT_SEARCH_RESULTS}]: "
        ).strip()

        try:

            limit = (
                int(raw_limit)
                if raw_limit
                else DEFAULT_SEARCH_RESULTS
            )

        except ValueError:

            print("\nInvalid result count.")

            return

        if not 1 <= limit <= MAX_SEARCH_RESULTS:

            print(
                f"\nResult count must be between "
                f"1 and {MAX_SEARCH_RESULTS}."
            )

            return

        request = ResearchSearchRequest(
            query=query,
            providers=options[choice],
            max_results=limit,
        )

        print("\nEXTERNAL SEARCH CONFIRMATION")

        print(
            f"Query: "
            f"{safe_text(request.query)}"
        )

        print(
            f"Providers: "
            f"{', '.join(request.providers)}"
        )

        print(
            f"Maximum results per provider: "
            f"{request.max_results}"
        )

        print(
            "\nYour search query will be transmitted "
            "to the selected external research APIs."
        )

        print(
            "Imported local documents will not "
            "be transmitted."
        )

        print(
            "No language model inference or "
            "automatic PDF download will occur."
        )

        confirmation = input(
            "\nProceed with external search? [y/N]: "
        ).strip().lower()

        if confirmation not in {"y", "yes"}:

            print("\nAcademic search cancelled.")

            return

        if engine is None:

            engine = get_research_engine()

        print("\nContacting academic research providers...")

        response = engine.search(
            request,
            confirmed=True,
        )

        display_academic_results(response)

        return response, request.query

    except ValidationError as exc:

        print(
            f"\nInvalid research request: "
            f"{safe_text(exc)}"
        )

    except (
        AcademicSearchError,
        ResearchClientError,
        DeduplicationError,
    ) as exc:

        print(
            f"\nATLAS academic research error: "
            f"{safe_text(exc)}"
        )

    except (KeyboardInterrupt, EOFError):

        print("\nAcademic search interrupted.")
