"""Movie-first exact ranking, preserving the existing hard-filter semantics."""
from service.graph import filter_where
from service.retrieval import Retriever
from .graph import candidate_match
from .evidence import FACETS, comment_supported


class AgenticRetriever(Retriever):
    async def vector(self, question, scope, limit=5):
        if self.settings.vector_backend != 'neo4j' or not scope.has_scope():
            return await super().vector(question, scope, limit)
        vector = await self.encoder.encode(question)
        where, params = filter_where(scope)
        # The accepted data package binds every comment to its movie. Seed from
        # 156 movie nodes, rather than scanning embedding-heavy Comment records.
        # DISTINCT avoids duplicate candidates when title aliases overlap.
        # All original comment filters remain, and EVERY scoped vector is ranked.
        return await self.graph.run(f'''{candidate_match(scope)} WHERE {where} AND c.embedding IS NOT NULL
            WITH c, vector.similarity.cosine(c.embedding, $vector) AS neo4j_score
            RETURN c.comment_id AS comment_id, (2*neo4j_score-1) AS similarity
            ORDER BY similarity DESC, comment_id LIMIT $limit''',
            {**params, 'vector': vector, 'limit': limit})

    async def condition_candidates(self, scope, req, limit=40):
        """Bounded lexical complement, explicitly used by hybrid/Agent only.

        DB regexes are necessary coarse predicates; Python rechecks negation
        with the exact same rules as evidence acceptance. All values are params.
        Fetch cap+1 to distinguish exhausted search from a truncated scan.
        """
        if self.settings.vector_backend!='neo4j':
            return [],{'available':False,'exhaustive':False}
        where, params=filter_where(scope)
        conditions=[]
        if req.literal:
            conditions.append('c.text CONTAINS $required_literal')
            params['required_literal']=req.literal
        if req.same_comment:
            for i,name in enumerate(req.facets):
                conditions.append(f'c.text =~ $facet_{i}')
                params[f'facet_{i}']='(?s).*(?:'+FACETS[name][1]+').*'
        if not conditions:return [],{'available':False,'exhaustive':False}
        cap=self.settings.agentic_condition_scan_limit
        rows=await self.graph.run(f'''{candidate_match(scope)}
            WHERE {where} AND {' AND '.join(conditions)}
            RETURN c.comment_id AS comment_id, c.text AS text
            ORDER BY c.like_count DESC, comment_id LIMIT $scan_limit''',
            {**params,'scan_limit':cap+1})
        valid=[c for c in rows[:cap] if comment_supported(c,req)]
        return [{'comment_id':c['comment_id'],'condition_match':True} for c in valid[:limit]],{
            'available':True,'exhaustive':len(rows)<=cap and len(valid)<=limit,
            'coarse_rows':min(len(rows),cap),'scan_limit':cap,
            'matched_in_scanned_rows':len(valid),'returned':min(len(valid),limit),
            'basis':'literal_or_registered_facets; not_general_semantic_entailment'}
