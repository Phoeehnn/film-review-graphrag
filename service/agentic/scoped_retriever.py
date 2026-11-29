"""Movie-first exact ranking, preserving the existing hard-filter semantics."""
from service.graph import filter_where
from service.retrieval import Retriever


class AgenticRetriever(Retriever):
    async def vector(self, question, scope, limit=5):
        if self.settings.vector_backend != 'neo4j' or not scope.movies:
            return await super().vector(question, scope, limit)
        vector = await self.encoder.encode(question)
        where, params = filter_where(scope)
        # The accepted data package binds every comment to its movie. Seed from
        # 156 movie nodes, rather than scanning embedding-heavy Comment records.
        # DISTINCT avoids duplicate candidates when title aliases overlap.
        # All original comment filters remain, and EVERY scoped vector is ranked.
        return await self.graph.run(f'''MATCH (m:Movie)
            WHERE any(movie IN $filter_movies WHERE toLower(m.name) CONTAINS toLower(movie))
            MATCH (m)<-[:REVIEWS]-(c:Comment)
            WITH DISTINCT c WHERE {where} AND c.embedding IS NOT NULL
            WITH c, vector.similarity.cosine(c.embedding, $vector) AS neo4j_score
            RETURN c.comment_id AS comment_id, (2*neo4j_score-1) AS similarity
            ORDER BY similarity DESC, comment_id LIMIT $limit''',
            {**params, 'vector': vector, 'limit': limit})
