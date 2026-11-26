
from research.schemas import ResearchSource

from research.normalisation import (
    normalise_doi,
    base_arxiv_id,
)


class DeduplicationError(Exception):
    pass


class SourceDeduplicator:

    @staticmethod
    def identity_keys(source):

        keys = {
            f"source:{source.source_id}"
        }

        doi = normalise_doi(source.doi)

        if doi:

            keys.add(f"doi:{doi}")

        arxiv_id = base_arxiv_id(
            source.arxiv_id
        )

        if arxiv_id:

            keys.add(f"arxiv:{arxiv_id}")

        # Crossref may contain an arXiv DOI.

        if doi and doi.startswith(
            "10.48550/arxiv."
        ):

            identifier = base_arxiv_id(
                doi[len("10.48550/arxiv."):]
            )

            if identifier:

                keys.add(
                    f"arxiv:{identifier}"
                )

        return keys

    @staticmethod
    def metadata_score(source):

        score = 0

        if source.abstract:
            score += 5

        if source.authors:
            score += 2

        if source.doi:
            score += 2

        if source.publication_year:
            score += 1

        if source.publication_date:
            score += 1

        if source.venue:
            score += 1

        if source.pdf_url:
            score += 1

        if source.citation_count is not None:
            score += 1

        return score

    def select_preferred(self, sources):

        # Prefer a complete source record without
        # mixing metadata from different versions.

        return max(
            sources,
            key=self.metadata_score,
        )

    def deduplicate(self, sources):

        if not isinstance(sources, list):

            raise DeduplicationError(
                "Sources must be supplied as a list."
            )

        if not all(
            isinstance(source, ResearchSource)
            for source in sources
        ):

            raise DeduplicationError(
                "Invalid academic source record."
            )

        groups = []

        for source in sources:

            keys = self.identity_keys(source)

            matching_groups = [
                index
                for index, group in enumerate(groups)
                if keys.intersection(group["keys"])
            ]

            if not matching_groups:

                groups.append({
                    "keys": set(keys),
                    "sources": [source],
                })

                continue

            first_index = matching_groups[0]

            target = groups[first_index]

            target["keys"].update(keys)

            target["sources"].append(source)

            # Merge connected identity groups.

            for index in reversed(
                matching_groups[1:]
            ):

                previous = groups.pop(index)

                target["keys"].update(
                    previous["keys"]
                )

                target["sources"].extend(
                    previous["sources"]
                )

        unique_sources = [
            self.select_preferred(
                group["sources"]
            ).model_copy(deep=True)

            for group in groups
        ]

        duplicates_removed = (
            len(sources) - len(unique_sources)
        )

        return (
            unique_sources,
            duplicates_removed,
        )
