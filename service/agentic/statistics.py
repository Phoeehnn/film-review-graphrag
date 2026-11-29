"""Experiment-only monthly aggregation and evidence-complete table rendering."""
import re
from dataclasses import replace

from service.graph import filter_where
from service.statistics import MetricQuery, metric_metadata, render_ranked_table, requested_limit, NEGATIVE_EMOTIONS
from service.topics import friendly_value
from .statistical_intent import statistical_kind, intent_text


def scoped_match(scope):
    """Start at the small movie/topic catalogue, then traverse scoped comments."""
    where,params=filter_where(scope)
    if scope.movies:
        prefix='''MATCH (m:Movie)
            WHERE any(movie IN $filter_movies WHERE toLower(m.name) CONTAINS toLower(movie))
            MATCH (c:Comment)-[:REVIEWS]->(m)'''
    elif scope.topics:
        prefix='''MATCH (scope_topic:Topic)
            WHERE any(topic IN $filter_topics WHERE toLower(scope_topic.name) CONTAINS toLower(topic))
            MATCH (c:Comment)-[:BELONGS_TO]->(scope_topic)
            MATCH (c)-[:REVIEWS]->(m:Movie)'''
    else:
        prefix='MATCH (c:Comment)-[:REVIEWS]->(m:Movie)'
    return prefix+' WHERE '+where,params


def distribution_plan(request, scope):
    """Finite reviewed definitions, always executed against the actual scope."""
    q=intent_text(request.question)
    # Leave monthly and existing composite emotion/rate queries to their planners.
    if re.search(r'按月|每月|月度|趋势',q):return None
    kind=statistical_kind(request.question)
    base=replace(scope)
    if kind in ('emotions','negative_emotions') and not re.search(r'情绪(?:分布|指纹)|占比|比例|正面率|负面率',q):
        if kind=='negative_emotions':
            # Negative predicted emotions are not the low-star sentiment label.
            if not base.emotion and not base.emotions:base.emotions=list(NEGATIVE_EMOTIONS)
        match,params=scoped_match(base)
        if kind=='negative_emotions':
            match+=' AND c.emotion IN $negative_emotions'
            params['negative_emotions']=list(NEGATIVE_EMOTIONS)
        query=match+'''
            WITH m,c.emotion AS emotion,count(c) AS emotion_count
            WITH m,collect({emotion:emotion,emotion_count:emotion_count}) AS groups,
                sum(emotion_count) AS total
            UNWIND groups AS item
            RETURN m.name AS movie,item.emotion AS emotion,item.emotion_count AS emotion_count,total,
                round(100.0*item.emotion_count/total,2) AS emotion_pct
            ORDER BY movie,emotion_count DESC,emotion LIMIT 50'''
        definition=('按当前范围内的预测情绪计数，分别列出各电影的分布；情绪由模型预测，不是人工真值。'
                    +('仅统计失望、愤怒、厌恶；比例分母是符合范围的这三类负面情绪评论数，不是低星评论数。'
                      if kind=='negative_emotions' else '比例分母是该电影当前筛选范围内的全部评论。'))
        return MetricQuery('emotion_distribution',query,params,definition,
                           (('emotion_count','total','emotion_pct','预测情绪'),))
    if kind=='topics':
        match,params=scoped_match(base)
        query=match+'''
            MATCH (c)-[:BELONGS_TO]->(t:Topic)
            RETURN m.name AS movie,t.topic_id AS topic_id,t.name AS topic,count(c) AS comment_count
            ORDER BY movie,comment_count DESC,topic_id LIMIT 50'''
        return MetricQuery('movie_topic_distribution',query,params,
            '按各电影当前范围内评论的 BERTopic 主题归属计数；主题显示别名，按样本评论数降序。主题描述评论角度，不是电影题材。')
    if kind in ('topic_movie_rating','topic_movie_count'):
        if not scope.topics:
            from .nlu import ClarificationRequired
            raise ClarificationRequired('请明确要比较哪个评论主题，例如音乐配乐、喜剧娱乐或青春成长，再查询主题内的电影排名。')
        match,params=scoped_match(base)
        order='raw_avg DESC,comment_count DESC,movie' if kind=='topic_movie_rating' else 'comment_count DESC,movie'
        query=match+f'''
            WITH m,count(c) AS comment_count,avg(c.star) AS raw_avg
            RETURN m.name AS movie,comment_count,round(raw_avg,2) AS avg_star
            ORDER BY {order} LIMIT $limit'''
        return MetricQuery(kind,query,{**params,'limit':requested_limit(q)},
            ('“评价最好”按该主题内评论平均星级（1–5星）排序，同时展示样本数；样本少时均值不稳定，不等于全网口碑。'
             if kind=='topic_movie_rating' else
             '此处“受欢迎/集中”按该主题内的样本评论数衡量讨论量；平均星级仅供参考，不等于全网热度或喜爱程度。')
            +'只统计当前电影、主题、日期和其他筛选范围。')
    # Without grouping by Comment, count returns a real zero even on an empty
    # range. Keep explicit sentiment filters; inferred numerator words aren't filters.
    ratio=bool(re.search(r'(?:正面|负面).*(?:占比|比例)|正面率|负面率',q))
    simple_scope=bool(re.search(r'(?:指定|本次|当前|筛选|所选)范围',q))
    if ratio and simple_scope and not kind and not re.search(r'每部|各电影|对比|排名|最高|最低|情绪|各月|各年',q):
        if not request.filters.sentiment:base.sentiment=None
        match,params=scoped_match(base)
        query=match+'''
            RETURN count(c) AS total,
                count(CASE WHEN c.sentiment='正面' THEN 1 END) AS positive_count,
                count(CASE WHEN c.sentiment='负面' THEN 1 END) AS negative_count,
                CASE WHEN count(c)=0 THEN null ELSE round(100.0*count(CASE WHEN c.sentiment='正面' THEN 1 END)/count(c),2) END AS positive_pct,
                CASE WHEN count(c)=0 THEN null ELSE round(100.0*count(CASE WHEN c.sentiment='负面' THEN 1 END)/count(c),2) END AS negative_pct
            LIMIT 1'''
        return MetricQuery('scope_sentiment_rate',query,params,
            '正面/负面来自星级派生的 sentiment 标签；分母为本次实际筛选范围内的全部评论。没有样本时比例不可计算，不能记作0%。',
            (('positive_count','total','positive_pct','正面评论'),('negative_count','total','negative_pct','负面评论')))
    return None


def distribution_metadata(plan, rows, scope):
    metadata=metric_metadata(plan,rows)
    actual=scope.params()
    if 'filter_sentiment' not in plan.parameters:actual['sentiment']=None
    if plan.name=='emotion_distribution' and 'negative_emotions' in plan.parameters:
        actual['emotions']=plan.parameters['negative_emotions']
    metadata.update(resolved_filters=actual,comment_filters=scope.params())
    if plan.name=='scope_sentiment_rate':metadata['sentiment_source']='star_derived'
    # A complete per-movie distribution could exceed the outer safety cap.
    if plan.name in ('emotion_distribution','movie_topic_distribution') and len(rows)>=50:
        metadata['truncated']=True
    return metadata


def monthly_plan(request, scope):
    q=request.question
    if not re.search(r'按月|每月|月度',q):return None
    if not re.search(r'正面|负面',q) or not re.search(r'率|占比|比例',q):return None
    # Numerator labels must not accidentally restrict the denominator.
    base=replace(scope)
    if not request.filters.sentiment:base.sentiment=None
    where,params=filter_where(base)
    query=f'''MATCH (c:Comment)-[:REVIEWS]->(m:Movie) WHERE {where}
        AND c.date IS NOT NULL AND c.date <> ''
        WITH m.name AS movie,substring(toString(c.date),0,7) AS month,count(c) AS total,
            count(CASE WHEN c.sentiment='正面' THEN 1 END) AS positive_count,
            count(CASE WHEN c.sentiment='负面' THEN 1 END) AS negative_count
        WITH collect({{movie:movie,month:month,total:total,positive_count:positive_count,
            negative_count:negative_count}}) AS groups
        WITH groups,size(groups) AS total_groups UNWIND groups AS item
        RETURN item.movie AS movie,item.month AS month,item.total AS total,
            item.positive_count AS positive_count,item.negative_count AS negative_count,
            round(100.0*item.positive_count/item.total,2) AS positive_pct,
            round(100.0*item.negative_count/item.total,2) AS negative_pct,total_groups
        ORDER BY movie,month LIMIT 50'''
    return MetricQuery('monthly_sentiment',query,params,
        '按电影和年月分组，分母为每月实际筛选范围内的全部评论；正负面标签由星级派生。'
        '仅列有日期且有样本的月份，未列月份不能推定为零；最多展示50组。',
        (('positive_count','total','positive_pct','正面评论'),('negative_count','total','negative_pct','负面评论')))


def monthly_metadata(plan, rows, scope):
    metadata=metric_metadata(plan,rows)
    # Retain month in fact identity, even if different months have equal counts.
    metadata['rate_facts']=[dict(fact,month=row['month']) for row in rows
                            for fact in metric_metadata(plan,[row])['rate_facts']]
    metadata['truncated']=any(row.get('total_groups',0)>len(rows) for row in rows)
    actual=scope.params()
    if 'filter_sentiment' not in plan.parameters:actual['sentiment']=None
    metadata.update(resolved_filters=actual,sentiment_source='star_derived',comment_filters=scope.params())
    return metadata


def render_statistics(metadata, rows, evidence_id='g_1'):
    metric=metadata.get('metric')
    ranked=render_ranked_table(metric,friendly_value(rows),metadata.get('definition',''),evidence_id)
    if ranked:return ranked
    if metric=='scope_sentiment_rate':
        if rows and rows[0]['total']==0:
            return f'查询已正常执行：本次范围内有 0 条评论，比例的分母为 0，因此正面/负面占比不可计算，不能写成 0% [{evidence_id}]。'
        columns=(('total','范围内样本数'),('positive_count','正面数'),('positive_pct','正面 %'),
                 ('negative_count','负面数'),('negative_pct','负面 %'))
    elif metric=='emotion_distribution':
        columns=(('movie','电影'),('emotion','预测情绪'),('emotion_count','评论数'),('total','范围内样本数'),('emotion_pct','情绪 %'))
    elif metric=='movie_topic_distribution':
        columns=(('movie','电影'),('topic','评论主题'),('comment_count','样本评论数'))
    elif metric in ('topic_movie_count','topic_movie_rating'):
        columns=(('movie','电影'),('comment_count','主题内样本评论数'),('avg_star','平均星级（1–5）'))
    elif metric=='monthly_sentiment':
        columns=(('movie','电影'),('month','月份'),('total','月样本数'),('positive_count','正面数'),
                 ('positive_pct','正面 %'),('negative_count','负面数'),('negative_pct','负面 %'))
    elif metric=='movie_rates_and_emotions' and rows and all('emotion' in r for r in rows):
        columns=(('movie','电影'),('emotion','预测情绪'),('emotion_count','评论数'),('total','电影样本数'),
                 ('emotion_pct','情绪 %'),('positive_pct','正面 %'),('negative_pct','负面 %'))
    else:return ''
    if not rows:return ''
    lines=['| '+' | '.join(label for _,label in columns)+' | 证据 |',
           '| '+' | '.join('---' for _ in columns)+' | --- |']
    for row in friendly_value(rows):
        values=[str(row.get(key,'—')).replace('|','\\|').replace('\n',' ') for key,_ in columns]
        lines.append('| '+' | '.join(values)+f' | [{evidence_id}] |')
    lines+=['',metadata.get('definition','')+f' [{evidence_id}]']
    if metadata.get('truncated'):lines+=['结果超过50组，以上不是完整趋势；请缩小日期或电影范围。']
    return '\n'.join(lines)
