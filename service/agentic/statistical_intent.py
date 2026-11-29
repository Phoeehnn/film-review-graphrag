"""Experiment-only statistical intents, excluding quoted retrieval examples."""
import re

from service.statistics import requires_statistics


def intent_text(question):
    text = re.sub(r'“[^”]*”|「[^」]*」|『[^』]*』|"[^"\n]*"|\'[^\'\n]*\'', ' ', question)
    return re.sub(r'《[^》]*》', '《》', text)


def statistical_kind(question):
    q = intent_text(question)
    # A few individual comments are evidence examples, not a population count.
    if re.search(r'主要.{0,8}情绪|情绪.{0,8}(?:主要|为主)|情绪(?:分布|指纹)', q):
        return 'negative_emotions' if '负面情绪' in q else 'emotions'
    if re.search(r'主要讨论哪些(?:主题|话题)|(?:主题|话题).{0,8}(?:分布|讨论最多)', q):
        return 'topics'
    if re.search(r'(?:主题|话题).{0,25}哪些电影|哪些电影.{0,25}(?:主题|话题)', q):
        if re.search(r'评价最好|评分最高|平均星级最高', q):
            return 'topic_movie_rating'
        if re.search(r'最受欢迎|评论集中|讨论最多|评论最多', q):
            return 'topic_movie_count'
    return None


def needs_statistics(question):
    q = intent_text(question)
    return bool(statistical_kind(question) or requires_statistics(q) or re.search(
        r'评论(?:总数|数|量|条数).{0,8}(?:多少|超过|最多)|哪些电影.{0,10}超过|基本信息|概况|概览', q))
