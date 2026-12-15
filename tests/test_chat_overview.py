"""MS-1328: a question about a chat as a whole ("summarize my chat", "latest
telegram") reads the chat instead of searching it by similarity, and a chat
search where nothing clears the threshold still gives the model its best few
chunks (services/rag/chat_search.py, services/rag/conversation/intent.py)."""

import unittest
from types import SimpleNamespace

from langchain.schema import Document

from services.rag.chat_search import ChatSearchMixin
from services.rag.conversation.intent import chat_overview_mode
from services.rag.hybrid import drop_chat_fallback


def chunk(collection_id, index, source="Computer Science and Programming"):
    return Document(page_content=f"{collection_id} message {index}",
                    metadata={"source": source, "chunk_index": index, "data_type": "chat"})


class FakeStore:
    """A FAISS store as chat_search reads it: a docstore, and a search that
    returns (doc, raw score) pairs; relevance is the raw score itself."""

    def __init__(self, docs, scores=None):
        self.docstore = SimpleNamespace(_dict={str(i): d for i, d in enumerate(docs)})
        self.scores = scores or []

    def _select_relevance_score_fn(self):
        return lambda score: score

    def similarity_search_with_score_by_vector(self, vector, k):
        return list(zip(self.docstore._dict.values(), self.scores))[:k]


class Chats(ChatSearchMixin):
    def __init__(self, stores):
        self.stores = stores
        self.embeddings = SimpleNamespace(embed_query=lambda q: [0.0])

    def get_chat_vector_store(self, collection_id):
        return self.stores.get(collection_id)

    def extract_file_reference(self, question):
        return None


class OverviewModeTest(unittest.TestCase):
    def test_which_questions_read_the_chat_as_a_whole(self):
        self.assertEqual(chat_overview_mode("summarize", "summaryze isi chat saya", "summary isi chat"), "summary")
        self.assertEqual(chat_overview_mode("answer", "ringkas isi chat saya"), "summary")
        self.assertEqual(chat_overview_mode("answer", "check latest telegram saya", "latest telegram"), "latest")
        self.assertEqual(chat_overview_mode("answer", "apa pesan terakhir di grup?"), "latest")
        self.assertEqual(chat_overview_mode("summarize", "ringkas pesan terbaru"), "latest")
        self.assertIsNone(chat_overview_mode("answer", "siapa di grup yang membahas deadline proyek?"))

    def test_only_a_question_about_the_chat(self):
        # Documents selected too, and the question is not about the chat: search as usual.
        self.assertIsNone(chat_overview_mode("answer", "apa kebijakan cuti terbaru?"))
        self.assertIsNone(chat_overview_mode("summarize", "give me an overview of the leave policy"))
        # Chat is the only source: the question is about it.
        self.assertEqual(chat_overview_mode("answer", "apa yang terbaru?", chat_only=True), "latest")
        self.assertEqual(chat_overview_mode("summarize", "ringkas", chat_only=True), "summary")

    def test_a_topic_in_the_users_words_is_searched(self):
        self.assertIsNone(chat_overview_mode("summarize", "ringkas diskusi tentang harga di chat"))
        self.assertIsNone(chat_overview_mode("answer", "pesan terakhir di grup soal deadline", chat_only=True))
        # A topic word the router wrote ("summary about the chat") is not the user's.
        self.assertEqual(chat_overview_mode("summarize", "ringkas chat saya", "summary about the chat"), "summary")


class OverviewDocumentsTest(unittest.TestCase):
    def test_a_summary_spreads_across_the_whole_chat_in_order(self):
        docs = [chunk("a", i) for i in range(30)]
        chats = Chats({"a": FakeStore(list(reversed(docs)))})  # stored out of order
        picked = chats.chat_overview_documents(["a"], "summary")
        indexes = [d.metadata["chunk_index"] for d in picked]
        self.assertEqual(len(picked), 12)
        self.assertEqual((indexes[0], indexes[-1]), (0, 29))
        self.assertEqual(indexes, sorted(indexes))
        # A neutral score, so documents selected too are not pushed out.
        self.assertTrue(all(d.metadata["collection_id"] == "a" and d.metadata["similarity_score"] == 0.5
                            and not d.metadata["keep_tail"] for d in picked))

    def test_latest_takes_the_newest_chunks_and_keeps_their_end(self):
        chats = Chats({"a": FakeStore([chunk("a", i) for i in range(30)])})
        picked = chats.chat_overview_documents(["a"], "latest")
        self.assertEqual([d.metadata["chunk_index"] for d in picked], list(range(22, 30)))
        self.assertTrue(all(d.metadata["keep_tail"] for d in picked))

    def test_many_chats_stay_within_the_cap(self):
        stores = {f"c{n}": FakeStore([chunk(f"c{n}", i) for i in range(3)]) for n in range(10)}
        chats = Chats(stores)
        self.assertEqual(len(chats.chat_overview_documents(list(stores), "latest")), 8)
        self.assertEqual(len(chats.chat_overview_documents(list(stores) * 2, "summary")), 12)

    def test_a_short_chat_is_read_whole_and_chats_share_the_room(self):
        chats = Chats({"a": FakeStore([chunk("a", i) for i in range(5)]),
                       "b": FakeStore([chunk("b", i) for i in range(20)]),
                       "gone": None})
        picked = chats.chat_overview_documents(["a", "b", "gone"], "summary")
        by_chat = [d.metadata["collection_id"] for d in picked]
        self.assertEqual((by_chat.count("a"), by_chat.count("b")), (5, 6))
        self.assertEqual(chats.chat_overview_documents([], "summary"), [])

    def test_the_cached_index_is_not_changed(self):
        stored = [chunk("a", i) for i in range(3)]
        chats = Chats({"a": FakeStore(stored)})
        picked = chats.chat_overview_documents(["a"], "summary")
        picked[0].metadata["similarity_score"] *= 0.5
        self.assertNotIn("similarity_score", stored[0].metadata)


class BelowThresholdTest(unittest.TestCase):
    def test_the_best_few_chunks_are_kept_when_none_clears_the_threshold(self):
        docs = [chunk("a", i) for i in range(5)]
        # The scores from the Space log: one barely above zero, the rest negative.
        docs[2].page_content += " summary isi chat"  # the most query words, but not the best score
        chats = Chats({"a": FakeStore(docs, [0.027, -0.231, -0.263, -0.298, -0.390])})
        found = chats.search_across_chat_collections("summary isi chat", ["a"], top_k=5)
        self.assertEqual([d.metadata["chunk_index"] for d in found], [0, 1, 2])
        self.assertTrue(all(d.metadata["below_threshold"] for d in found))
        self.assertNotIn("below_threshold", docs[0].metadata)  # the cached index is not marked

    def test_fallback_chunks_give_way_to_other_sources(self):
        fallback = Document(page_content="x", metadata={"below_threshold": True})
        found = Document(page_content="y", metadata={})
        results = {"chat_documents": [fallback], "pdf_documents": [found]}
        drop_chat_fallback(results)
        self.assertEqual(results["chat_documents"], [])
        alone = {"chat_documents": [fallback], "pdf_documents": []}
        drop_chat_fallback(alone)
        self.assertEqual(alone["chat_documents"], [fallback])
        real = {"chat_documents": [found], "pdf_documents": [found]}
        drop_chat_fallback(real)
        self.assertEqual(real["chat_documents"], [found])

    def test_chunks_above_the_threshold_are_used_as_before(self):
        docs = [chunk("a", i) for i in range(3)]
        chats = Chats({"a": FakeStore(docs, [0.62, 0.4, -0.1])})
        found = chats.search_across_chat_collections("deadline", ["a"], top_k=3)
        self.assertEqual([d.metadata["chunk_index"] for d in found], [0, 1])


if __name__ == "__main__":
    unittest.main()
