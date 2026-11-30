"""Read-only candidate queries anchored on the smallest known entity family."""
from service.graph import GraphStore, filter_where


def candidate_match(scope):
    # Keep filter_where after traversal: seeding is an optimization, never a
    # replacement for any movie/topic/date/rating/emotion hard constraint.
    if scope.movies:
        return '''MATCH (m:Movie)
            WHERE any(movie IN $filter_movies WHERE toLower(m.name) CONTAINS toLower(movie))
            MATCH (m)<-[:REVIEWS]-(c:Comment) WITH DISTINCT c'''
    if scope.topics:
        return '''MATCH (t:Topic)
            WHERE any(topic IN $filter_topics WHERE toLower(t.name) CONTAINS toLower(topic))
            MATCH (t)<-[:BELONGS_TO]-(c:Comment) WITH DISTINCT c'''
    if scope.sentiment:
        return '''MATCH (s:Sentiment {name:$filter_sentiment})
            MATCH (s)<-[:HAS_SENTIMENT]-(c:Comment) WITH DISTINCT c'''
    if scope.emotion:
        return '''MATCH (e:Emotion {name:$filter_emotion})
            MATCH (e)<-[:HAS_EMOTION]-(c:Comment) WITH DISTINCT c'''
    if scope.emotions:
        return '''MATCH (e:Emotion) WHERE e.name IN $filter_emotions
            MATCH (e)<-[:HAS_EMOTION]-(c:Comment) WITH DISTINCT c'''
    return 'MATCH (c:Comment) WITH c'


class AgenticGraphStore(GraphStore):
    async def liked_candidates(self, scope, limit=20):
        where, params = filter_where(scope)
        return await self.run(f'''{candidate_match(scope)} WHERE {where}
            RETURN c.comment_id AS comment_id
            ORDER BY c.like_count DESC, comment_id LIMIT $limit''', {**params,'limit':limit})
