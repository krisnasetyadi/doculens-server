"""Searching chat collections (WhatsApp, Telegram).

Mixin of services.rag.processor.PDFQAProcessor; the methods were moved
verbatim from that class by MS-657."""
import logging
from config import config
from typing import List, Optional

from langchain.schema import Document

logger = logging.getLogger(__name__)


def _spread(items: List, count: int) -> List:
    """`count` items spread evenly from the first to the last."""
    if len(items) <= count:
        return list(items)
    if count == 1:
        return [items[-1]]
    step = (len(items) - 1) / (count - 1)
    return [items[round(i * step)] for i in range(count)]


class ChatSearchMixin:
    # Reading a chat as a whole (MS-1328): at most this many chunks go to the
    # model, like build_summary_results does for documents.
    CHAT_OVERVIEW_MAX_CHUNKS = 12
    # "latest" is an ordinary answer, whose context holds at most 8 sources
    # (services/rag/answer.py), so no more than that are taken.
    CHAT_LATEST_MAX_CHUNKS = 8
    # The score a chunk read this way gets: about what a fair document hit
    # gets, so with documents also selected the chat does not push every
    # document passage out of the answer.
    CHAT_OVERVIEW_SCORE = 0.5
    # When no chunk clears the similarity threshold, the best few still go to
    # the model: the user chose this chat, and an empty context makes the
    # answer say the chat is empty.
    CHAT_FALLBACK_CHUNKS = 3

    def chat_overview_documents(self, collection_ids: List[str], mode: str) -> List:
        """The chunks of the chosen chats in conversation order, for a
        question about a chat as a whole: "summary" spreads them across the
        whole conversation (its last chunk included), "latest" takes the
        newest ones. Each chat collection is read in its own order
        (chunk_index), so one long chat doesn't crowd out the others."""
        per_chat = []
        for collection_id in collection_ids:
            vector_store = self.get_chat_vector_store(collection_id)
            if not vector_store:
                continue
            try:
                stored = list(vector_store.docstore._dict.values())
            except Exception as e:
                logger.warning(f"chat overview: could not read {collection_id}: {e}")
                continue
            stored.sort(key=lambda d: (d.metadata.get("source") or "", d.metadata.get("chunk_index") or 0))
            if stored:
                per_chat.append((collection_id, stored))
        if not per_chat:
            return []
        cap = self.CHAT_LATEST_MAX_CHUNKS if mode == "latest" else self.CHAT_OVERVIEW_MAX_CHUNKS
        share = max(1, cap // len(per_chat))
        picked = []
        for collection_id, stored in per_chat:
            for doc in stored[-share:] if mode == "latest" else _spread(stored, share):
                picked.append((collection_id, doc))
        # More chats than room: the cap holds, the first chats chosen first.
        picked = picked[:cap]
        # Copies: the stored documents belong to the cached index. In "latest"
        # the newest messages are at a chunk's end, so the end is what is kept
        # when the answer shortens a long chunk.
        docs = [
            Document(page_content=d.page_content,
                     metadata={**d.metadata, "collection_id": collection_id,
                               "similarity_score": self.CHAT_OVERVIEW_SCORE, "keep_tail": mode == "latest"})
            for collection_id, d in picked
        ]
        logger.info(f"📱 Chat overview ({mode}): {len(docs)} chunks from {len(per_chat)} chat(s)")
        return docs

    def _load_collection_keywords(self, collection_id: str) -> List[str]:
        """Load saved keywords from collection metadata"""
        import json
        import os
        
        metadata_path = os.path.join(config.chat_index_folder, collection_id, "metadata.json")
        
        try:
            if os.path.exists(metadata_path):
                with open(metadata_path, encoding='utf-8') as f:
                    metadata = json.load(f)
                    keywords = metadata.get('keywords', [])
                    if keywords:
                        logger.debug(f"📚 Loaded {len(keywords)} keywords for {collection_id}")
                        return keywords
        except Exception as e:
            logger.warning(f"Failed to load keywords for {collection_id}: {e}")
        
        return []  # Return empty list if no keywords found

    def _expand_chat_query(self, query: str) -> List[str]:
        """Expand query with variations for better chat search"""
        queries = [query]
        query_lower = query.lower()
        
        # Common Indonesian synonyms/variations for chat context
        expansions = {
            'nik': ['nomor induk karyawan', 'employee id', 'id karyawan'],
            'cuti': ['leave', 'libur', 'off', 'saldo cuti'],
            'sisa': ['remaining', 'tersisa', 'balance'],
            'berapa': ['what is', 'jumlah', 'total'],
            'nama': ['name', 'siapa'],
            'email': ['alamat email', 'mail'],
            'telepon': ['phone', 'hp', 'nomor telepon'],
        }
        
        # Add expanded queries
        for term, synonyms in expansions.items():
            if term in query_lower:
                for syn in synonyms[:2]:  # Limit to avoid too many queries
                    expanded = query_lower.replace(term, syn)
                    if expanded not in queries:
                        queries.append(expanded)
        
        return queries[:3]  # Limit to 3 queries max

    def search_across_chat_collections(
        self, 
        question: str, 
        collection_ids: Optional[List[str]] = None,
        file_filter: Optional[str] = None,
        top_k: int = 5
    ) -> List:
        """Search the given chat collections, with optional file filtering. The
        caller picks them (get_user_chat_collections): chats are private to
        whoever added them, so there is no "all chats" default (MS-913)."""
        collection_ids = collection_ids or []

        # Auto-detect file reference if not explicitly provided
        if file_filter is None:
            file_filter = self.extract_file_reference(question)
        
        if not collection_ids:
            logger.info("No chat collections available")
            return []
        
        all_results = []
        # Chunks below the threshold, kept so the best few can still be used (CHAT_FALLBACK_CHUNKS).
        below_threshold = []

        # Expand query for better search coverage
        search_queries = self._expand_chat_query(question)
        logger.info(f"🔍 Searching with queries: {search_queries}")
        
        # Embed each query variant once and reuse the vector across all
        # collections, instead of re-embedding the same text per collection.
        query_vectors = [(query, self.embeddings.embed_query(query)) for query in search_queries]

        for collection_id in collection_ids:
            vector_store = self.get_chat_vector_store(collection_id)
            if not vector_store:
                continue

            try:
                # Search with multiple query variations
                seen_content_hashes = set()
                relevance_score_fn = vector_store._select_relevance_score_fn()

                for _query, query_vector in query_vectors:
                    docs_and_scores = vector_store.similarity_search_with_score_by_vector(
                        query_vector, k=top_k
                    )
                    results = [(doc, relevance_score_fn(score)) for doc, score in docs_and_scores]

                    for doc, score in results:
                        # Deduplicate by content hash
                        content_hash = hash(doc.page_content[:100])
                        if content_hash in seen_content_hashes:
                            continue
                        seen_content_hashes.add(content_hash)
                        
                        source_file = doc.metadata.get('source', '').lower()
                        content_lower = doc.page_content.lower()
                        
                        # Log all results for debugging
                        logger.info(f"🔍 Found: {source_file} with score {score:.3f}")
                        
                        # Apply file filter if specified
                        if file_filter and file_filter.lower() not in source_file:
                            logger.debug(f"⏭️ Skipping {source_file} - doesn't match filter: {file_filter}")
                            continue
                        
                        # Multi-level boosting strategy
                        boosted_score = score
                        boost_reasons = []
                        
                        # 1. Filename matching boost
                        if file_filter and file_filter.lower() in source_file:
                            boosted_score *= 1.8
                            boost_reasons.append("filename_match")
                        
                        # 2. Load saved keywords from metadata (dynamic!)
                        saved_keywords = self._load_collection_keywords(collection_id)
                        
                        # 3. Content keyword matching boost (use saved keywords dynamically)
                        question_lower = question.lower()
                        question_words = set(question_lower.split())
                        
                        # Check for keywords match
                        keyword_matches = 0
                        matched_keywords = []
                        
                        for keyword in saved_keywords:
                            if keyword in question_lower and keyword in content_lower:
                                keyword_matches += 1
                                matched_keywords.append(keyword)
                        
                        # Boost based on keyword density
                        if keyword_matches >= 2:
                            keyword_boost = 1.5
                            boosted_score *= keyword_boost
                            boost_reasons.append(f"{keyword_matches}_keywords[{','.join(matched_keywords[:3])}]")
                            logger.info(f"🎯 Keyword boost for {source_file}: {keyword_matches} matches ({matched_keywords[:5]})")
                        
                        if boost_reasons:
                            logger.info(f"⬆️ Boosted score for {source_file}: {score:.3f} → {boosted_score:.3f} ({', '.join(boost_reasons)})")
                        
                        # Use VERY low threshold since FAISS relevance scores can be negative
                        # The key is to compare relative scores, not absolute values
                        threshold = 0.0 if file_filter else 0.05  # Allow negative scores with filtering
                        
                        if boosted_score >= threshold or (file_filter and file_filter.lower() in source_file):
                            # If file filter matches, always include regardless of score
                            doc.metadata['similarity_score'] = float(boosted_score)
                            doc.metadata['original_score'] = float(score)
                            doc.metadata['collection_id'] = collection_id
                            all_results.append(doc)
                            logger.info(f"✅ Added {source_file} (score: {boosted_score:.3f})")
                        else:
                            logger.debug(f"⏭️ Skipped {source_file} with score {boosted_score:.3f} < {threshold}")
                            # A copy: the fallback marks it, and the stored one belongs to the cached index.
                            below_threshold.append(Document(page_content=doc.page_content, metadata={
                                **doc.metadata, 'similarity_score': float(boosted_score),
                                'original_score': float(score), 'collection_id': collection_id,
                            }))
                        
            except Exception as e:
                logger.error(f"Error searching chat collection {collection_id}: {e}")
                continue
        
        if not all_results and below_threshold:
            # MS-1328: nothing cleared the threshold (normalised embeddings give
            # scores below zero for wording that differs), but the user chose
            # this chat: the best few chunks still go to the model, which says
            # when they don't answer the question.
            below_threshold.sort(key=lambda d: d.metadata.get('similarity_score', 0), reverse=True)
            all_results = below_threshold[:self.CHAT_FALLBACK_CHUNKS]
            for doc in all_results:
                # hybrid_search drops these when another source found something.
                doc.metadata['below_threshold'] = True
            logger.info(f"📱 No chat chunk cleared the threshold; keeping the best {len(all_results)}")

        # Re-rank results based on keyword content match with query
        question_lower = question.lower()
        question_words = set(question_lower.split())
        
        for doc in all_results:
            content_lower = doc.page_content.lower()
            
            # Count how many query words appear in content
            word_matches = sum(1 for word in question_words if word in content_lower and len(word) > 2)
            
            # Boost score based on keyword overlap. Only a positive score: a
            # negative one (a fallback chunk) would sink further, ranking the
            # chunk with the most query words last.
            current_score = doc.metadata.get('similarity_score', 0)
            content_boost = 1 + (word_matches * 0.2)  # 20% boost per matching word
            if current_score > 0:
                doc.metadata['similarity_score'] = current_score * content_boost
            doc.metadata['keyword_matches'] = word_matches
            
            if word_matches > 0:
                logger.info(f"📝 Content re-rank for {doc.metadata.get('source', '')}: {word_matches} word matches, score: {current_score:.3f} → {doc.metadata['similarity_score']:.3f}")
        
        # Sort by updated score
        all_results.sort(key=lambda x: x.metadata.get('similarity_score', 0), reverse=True)
        
        filter_info = f" (filtered by: {file_filter})" if file_filter else ""
        logger.info(f"📱 Found {len(all_results)} chat results{filter_info}")
        
        if file_filter and len(all_results) == 0:
            logger.warning(f"⚠️ No results found with file filter '{file_filter}'. Try broader search.")
        
        return all_results[:top_k * 2]  # Return more context for chats
