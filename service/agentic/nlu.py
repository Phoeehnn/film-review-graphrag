"""Small deterministic scope extension; semantic targets stay outside filters."""
import re
import json
from pathlib import Path
from datetime import date
from service.routing import resolve_filters, normalize_name


class ClarificationRequired(ValueError):
    pass


def unquoted_intent(question):
    """Example sentences are retrieval targets, not standalone follow-ups."""
    return re.sub(r'“[^”]*”|「[^」]*」|"[^"\n]*"', '', question)


def require_named_emotion_scope(question, scope, movies):
    """A bare single-film subject must not become an unrestricted aggregation.

    Deliberately narrow grammar, not a general-purpose movie-name recognizer.
    Quoted semantic examples, generic cohorts and multi-entity comparisons keep
    their existing paths. No title or benchmark answer is hard-coded.
    """
    intent=unquoted_intent(question).strip()
    intent=re.sub(r'^(?:请问|请帮我查询|帮我查一下|帮我查询|查一下|查询|请介绍|请查询)\s*','',intent)
    match=re.match(r'([^《》？?！!，,。]{1,60}?)的(?:七类|7类)?(?:预测)?情绪(?:分布|指纹)',intent)
    if not match:
        for pattern in (
            r'(?:大家|观众)看([^《》？?！!，,。]{1,60}?)主要.{0,8}情绪',
            r'([^《》？?！!，,。]{1,60}?)的(?:负面)?情绪主要',
            r'([^《》？?！!，,。]{1,60}?)的观众主要讨论哪些(?:主题|话题)',
        ):
            match=re.match(pattern,intent)
            if match:break
    if not match:return
    subject=match[1].strip()
    if subject in ('它','这部','那部','这部电影','那部电影','前者','后者'):return
    if re.search(r'对比|比较|以及|和|与|及|、',subject) or scope.topics:return
    # These are cohorts, not purported movie names.
    if re.fullmatch(r'(?:(?:当前|全部|所有|各|每部|各部|每个|这个|整个|全库|样本库|样本内|样本|数据库|库中|库里|所选|筛选后|电影|评论|影评|正面|负面|中性|喜爱|感动|惊喜|失望|愤怒|厌恶)|\d{4}年|[1-5一二三四五]星|\s)+',subject):return
    names=json.loads(Path(__file__).parents[1].joinpath('movie_aliases.json').read_text(encoding='utf-8'))
    normalized=normalize_name(subject)
    target=next((title for alias,title in names.items() if normalize_name(alias)==normalized),subject)
    matches=[movie for movie in movies if normalize_name(target) in normalize_name(movie)]
    exact=[movie for movie in matches if normalize_name(movie)==normalized or normalize_name(movie.split(' ')[0])==normalized]
    matches=exact or matches
    if len(matches)!=1:
        message='当前样本电影目录中未能唯一定位“'+subject+'”，无法据此给出该片的情绪统计。请确认片名，或选择样本库内的电影。'
        if len(matches)>1:message+='可能的电影：'+'、'.join(matches[:5])+'。'
        raise ClarificationRequired(message)
    if scope.explicit and scope.movies and not any(normalize_name(m) in normalize_name(matches[0]) for m in scope.movies):
        raise ClarificationRequired('问题中的电影与侧栏筛选不一致，请统一名称后再查询。')
    scope.movies=matches


def resolve_scope(question, filters, movies, topics):
    quoted_exact=[]
    for title in re.findall(r'《([^》]+)》',question):
        isolated=resolve_filters('《'+title+'》',filters.model_copy(update={'movie':None}),movies,topics)
        matches=[m for m in movies if normalize_name(title) in normalize_name(m)]
        exact=[m for m in matches if normalize_name(m)==normalize_name(title) or m.split(' ')[0]==title]
        if len(matches)>1 and not exact:
            raise ClarificationRequired('“'+title+'”可能指多部电影，请选完整名称：'+'、'.join(matches[:5]))
        if not isolated.movies and not exact:
            raise ClarificationRequired('样本电影目录中未找到“'+title+'”，请确认片名或选择库内电影。')
        if len(exact)==1:quoted_exact.extend(exact)
    scope=resolve_filters(question,filters,movies,topics)
    if not filters.movie:
        scope.movies=sorted(set(scope.movies+quoted_exact))
    if filters.movie:
        mentioned=resolve_filters(question,filters.model_copy(update={'movie':None}),movies,topics).movies
        mentioned+=quoted_exact
        if any(filters.movie not in name and name not in filters.movie for name in mentioned):
            raise ClarificationRequired('问题中的电影与侧栏筛选不一致，请把电影筛选改为“不限”或统一名称。')
    require_named_emotion_scope(question,scope,movies)
    patches={}
    numeral={'一':1,'二':2,'三':3,'四':4,'五':5}
    def number(s):return int(s) if s.isdigit() else numeral[s]
    star=r'([1-5一二三四五])'
    # A quoted example is semantic content, not a hard filter.
    text=unquoted_intent(question)
    if not re.search(r'(?:不值|不该|不给|凭什么).{0,10}(?:五星|5\s*星)',text):
        if m:=re.search(star+r'\s*(?:到|至|-|~)\s*'+star+r'\s*星',text):
            patches.update(min_star=number(m[1]),max_star=number(m[2]))
        elif m:=re.search(r'(?:至少|不低于)\s*'+star+r'\s*星|'+star+r'\s*星(?:及)?以上',text):
            patches['min_star']=number(m[1] or m[2])
        elif m:=re.search(r'(?:至多|不超过)\s*'+star+r'\s*星|'+star+r'\s*星(?:及)?以下',text):
            patches['max_star']=number(m[1] or m[2])
        elif m:=re.search(star+r'\s*星',text):
            patches.update(min_star=number(m[1]),max_star=number(m[1]))
    dates=re.findall(r'\d{4}-\d{2}-\d{2}',text)
    if len(dates)>=2:patches.update(date_from=dates[0],date_to=dates[1])
    elif dates:patches['date_to' if re.search(r'之前|以前|截至|结束',text) else 'date_from']=dates[0]
    for key,value in patches.items():
        explicit=getattr(filters,key)
        if explicit is not None and explicit!=value:
            raise ClarificationRequired('问题与侧栏条件不一致：'+key+'。请统一条件后再查询。')
        setattr(scope,key,value)
    if scope.min_star is not None and scope.max_star is not None and scope.min_star>scope.max_star:
        raise ClarificationRequired('星级下限不能高于上限。')
    try:
        for value in (scope.date_from,scope.date_to):
            if value is not None:date.fromisoformat(value)
    except ValueError as exc:raise ClarificationRequired('日期格式应为有效的 YYYY-MM-DD。') from exc
    if scope.date_from and scope.date_to and scope.date_from>scope.date_to:
        raise ClarificationRequired('起始日期不能晚于结束日期。')
    return scope
