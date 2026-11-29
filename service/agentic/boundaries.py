"""Domain capability boundaries, kept separate from retrieval miss decisions."""
import re
from service.topics import unsupported_scope_reason, GENRES


def unsupported_request(question,filters=None):
    existing=unsupported_scope_reason(question,filters)
    if existing:return existing
    # A quoted review about 'tomorrow' is data, not a forecast request.
    intent=re.sub(r'“[^”]*”|「[^」]*」|"[^"\n]*"','',question)
    if re.search(r'(?:'+GENRES+r')(?:片|电影)',intent) and re.search(r'平均|占比|排名|多少|哪些|总数|统计',intent):
        return '当前图谱没有电影题材字段，无法确定这类电影的完整范围。请指定电影名称或现有评论主题，不能凭常识临时拼电影名单。'
    if re.search(r'(预测|预计|预估|会是|将会).{0,20}(评分|票房|收入)|(?:明天|下周|明年).{0,15}(?:评分|票房)',intent):
        return '当前服务分析历史影评样本，不能据此预测未来评分或票房。可以查询样本内已记录的评价。'
    if re.search(r'(?:实时|最新|今天|刚刚|此刻|现在的).{0,15}(?:豆瓣|评论|影评|评分|票房)|(?:豆瓣|评论|影评|评分).{0,12}(?:实时|最新|今天|刚刚)',intent):
        return '当前问答库是固定的历史样本，没有接入实时豆瓣评论或评分；不能把历史记录当作最新结果。'
    if re.search(r'(?:票房|制作成本|投资成本|回本率|利润率)',intent) and not re.search(r'(?:评论|影评).{0,8}(?:提到|谈到|说)|(?:找|检索).{0,20}(?:评论|影评)',intent):
        return '当前图谱没有票房或制作成本字段，无法计算相关收益；可以分析已收录的影评。'
    return None
