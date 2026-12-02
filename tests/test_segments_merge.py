import unittest
from unittest import mock

from xlanguage_dubbing.core.models import Segment
from xlanguage_dubbing.segments.merge import merge_segments
from xlanguage_dubbing.segments.sentence import merge_sentence_units
from xlanguage_dubbing.segments.spacy_split import chunk_segments_for_spacy


class NestedSegmentMergeTests(unittest.TestCase):
    def setUp(self):
        self.segments = [
            Segment(0, 0, 10, "First phrase", speaker_id="SPEAKER_00"),
            Segment(1, 1, 2, "nested phrase", speaker_id="SPEAKER_00"),
            Segment(2, 10, 11, "following phrase", speaker_id="SPEAKER_00"),
        ]

    def test_all_merge_paths_preserve_outer_end_and_following_gap(self):
        mergers = [
            merge_segments,
            lambda segments: merge_sentence_units(
                segments, max_sentences=3, merge_max_chars=200, max_gap_sec=0.1,
            ),
            lambda segments: chunk_segments_for_spacy(
                segments, max_sec=12, max_chars=200, max_gap_sec=0.1,
            ),
        ]
        for merger in mergers:
            with self.subTest(merger=merger):
                result = merger(self.segments)
                self.assertEqual(len(result), 1)
                self.assertEqual((result[0].start, result[0].end), (0, 11))
                self.assertEqual(result[0].text_src, "First phrase nested phrase following phrase")

    def test_duration_limit_uses_the_entire_nested_union(self):
        with mock.patch("xlanguage_dubbing.segments.merge.MERGE_MAX_SEC", 5):
            merged = merge_segments(self.segments[:2])
        chunked = chunk_segments_for_spacy(
            self.segments[:2], max_sec=5, max_chars=200, max_gap_sec=0.1,
        )
        for result in (merged, chunked):
            self.assertEqual(len(result), 2)
            self.assertEqual([segment.end for segment in result], [10, 2])


if __name__ == "__main__":
    unittest.main()
