import unittest

from examples.minimal_rag import Document, Passage, assemble_context, chunk_document, rank_passages


class ChunkDocumentTests(unittest.TestCase):
    def test_overlapping_chunks_preserve_word_boundaries(self):
        document = Document("guide", "Guide", "one two three four five six")
        passages = chunk_document(document, chunk_size=4, overlap=2)

        self.assertEqual([passage.text for passage in passages], ["one two three four", "three four five six"])
        self.assertEqual([passage.passage_id for passage in passages], ["guide::p0001", "guide::p0002"])

    def test_invalid_overlap_is_rejected(self):
        with self.assertRaises(ValueError):
            chunk_document(Document("guide", "Guide", "some text"), chunk_size=3, overlap=3)


class RetrievalTests(unittest.TestCase):
    def test_ranker_prefers_matching_evidence(self):
        passages = [
            Passage("p1", "d1", "Interruption", "Record the service interruption duration in the incident log."),
            Passage("p2", "d2", "Inventory", "Store replacement components in the approved cabinet."),
        ]

        results = rank_passages("service interruption duration", passages, limit=2)

        self.assertEqual(results[0][0].passage_id, "p1")
        self.assertEqual(len(results), 1)

    def test_context_respects_character_budget_without_truncation(self):
        first = Passage("p1", "d1", "Title", "Evidence text.")
        second = Passage("p2", "d2", "Title", "More evidence.")

        context = assemble_context([(first, 1.0), (second, 0.5)], max_characters=40)

        self.assertIn("[p1]", context)
        self.assertNotIn("[p2]", context)


if __name__ == "__main__":
    unittest.main()
