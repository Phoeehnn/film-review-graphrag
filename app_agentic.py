"""Independent experiment shell; reuse the original styling and components."""
import os
from pathlib import Path
import streamlit as st
from ui.presentation import apply_theme,brand

st.set_page_config(page_title='影评知图 · Agentic 实验版',page_icon='◈',layout='wide')
apply_theme()
with st.sidebar:
    brand()
    st.caption('Agentic 实验版 · 独立运行')
    if os.getenv('AGENTIC_ALLOW_MODEL_CALLS','false').lower()!='true':
        st.caption('当前可用本地检索和免模型统计。付费答案生成默认关闭。')
    menu=st.container()
ROOT=Path(__file__).resolve().parent
pages=[st.Page(ROOT/'pages/4_智能问答.py',title='智能问答',icon=':material/chat_bubble:',default=True)]
review_pages={}
for key,filename,title,url in [('patched','7_Agentic修后复核.py','已完成 · 14份修复复核','review-new'),
                               ('baseline','8_Agentic历史复核.py','已完成 · 152份冻结对照','review-baseline')]:
    if os.getenv('AGENTIC_REVIEW_ENABLED','true').lower()=='true' and (ROOT/'pages'/filename).is_file():
        page=st.Page(ROOT/'pages'/filename,title=title,icon=':material/fact_check:',url_path=url)
        pages.append(page);review_pages[key]=page
pages += [st.Page(ROOT/'pages/0_项目与图谱.py',title='项目与图谱',icon=':material/hub:',url_path='about'),
       st.Page(ROOT/'pages/3_使用指南.py',title='使用指南',icon=':material/menu_book:',url_path='guide')]
navigation=st.navigation(pages,position='hidden')
with menu:
    for page in pages:st.page_link(page)
# A root URL offers a fresh-session entry when a browser retains an old page hash.
requested_review=st.query_params.get('review')
if requested_review in review_pages:
    del st.query_params['review']
    st.switch_page(review_pages[requested_review])
navigation.run()
