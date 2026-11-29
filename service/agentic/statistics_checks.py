"""Keep star-derived sentiment definitions separate from predicted emotions."""
import re


def normalize_metric_metadata(metadata, rows, scope):
    metadata=dict(metadata)
    if metadata.get('metric')=='movie_rates_and_emotions' and not any('emotion' in row for row in rows):
        metadata['definition']='正面/负面按评论星级派生的 sentiment 标签统计；分母为实际查询范围内的全部评论，不是按七类预测情绪分组。'
        metadata['sentiment_source']='star_derived'
        params=metadata.get('parameters',{})
        actual=scope.params()
        if 'filter_sentiment' not in params:actual['sentiment']=None
        metadata['resolved_filters']=actual
        metadata['comment_filters']=scope.params()
    return metadata


def check_metric_explanation(answer, evidence):
    star_rates=any(e.kind=='aggregate' and e.data.get('sentiment_source')=='star_derived' for e in evidence)
    if star_rates and re.search(r'按(?:七类)?预测情绪分组',answer):
        answer=re.sub(r'按(?:七类)?预测情绪分组(?:统计)?','按星级派生的正负面标签统计',answer)
        return answer,[{'code':'SENTIMENT_SOURCE_CORRECTED','message':'已纠正正负面占比的标签来源：该统计使用星级派生态度，不是预测情绪。'}]
    return answer,[]
