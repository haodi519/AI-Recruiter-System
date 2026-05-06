import streamlit as st
import pandas as pd
import numpy as np
import zipfile
import os
import plotly.express as px
from PyPDF2 import PdfReader
from docx import Document
from sentence_transformers import SentenceTransformer
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer

# --- 1. 部署环境初始化 ---
# 自动设置镜像源，解决云端部署连接 Hugging Face 失败的问题
os.environ["HF_ENDPOINT"] = "https://hf-mirror.com"

# --- 2. 页面配置 ---
st.set_page_config(
    page_title="AI 智能招聘决策看板", 
    page_icon="🎯", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# 自定义 CSS 样式优化
# 注意：已修复为 unsafe_allow_html=True
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

# --- 3. 核心算法引擎 (带缓存优化) ---
@st.cache_resource
def load_model():
    """加载深度学习语义模型"""
    return SentenceTransformer('all-MiniLM-L6-v2')

@st.cache_data
def process_job_library(uploaded_zip):
    """预处理职位库：解析并计算向量，避免重复计算提升性能"""
    job_data = []
    with zipfile.ZipFile(uploaded_zip, 'r') as z:
        for file_info in z.infolist():
            if file_info.filename.endswith((".xls", ".xlsx")):
                with z.open(file_info) as f:
                    content = pd.read_excel(f).astype(str).fillna('').values.flatten()
                    job_data.append({
                        "filename": file_info.filename,
                        "text": " ".join(content)
                    })
    
    df = pd.DataFrame(job_data)
    model = load_model()
    # 预计算所有 JD 的向量
    df['embeddings'] = list(model.encode(df['text'].tolist(), show_progress_bar=False))
    return df

def get_text_from_file(file):
    """通用文件内容解析器"""
    if file.name.endswith(".pdf"):
        reader = PdfReader(file)
        return " ".join([page.extract_text() for page in reader.pages if page.extract_text()])
    elif file.name.endswith(".docx"):
        doc = Document(file)
        return " ".join([p.text for p in doc.paragraphs])
    return ""

# --- 4. 侧边栏：职位库配置 ---
with st.sidebar:
    st.title("⚙️ 系统配置")
    st.subheader("第一步：上传职位库 (JD)")
    uploaded_zip = st.file_uploader("上传包含多个 Excel 的 ZIP 包", type="zip")
    
    if uploaded_zip:
        with st.spinner("正在构建职位向量库..."):
            job_library_df = process_job_library(uploaded_zip)
        st.success(f"✅ 已成功索引 {len(job_library_df)} 个岗位")
    st.divider()
    st.info("💡 提示：系统会自动利用行业基准模型进行语义对齐分析。")

# --- 5. 主界面布局 ---
st.title("🚀 AI Recruitment Matching Dashboard")
st.caption("基于深度语义分析的候选人岗位匹配系统")

if not uploaded_zip:
    st.warning("👈 请先在左侧侧边栏上传职位库 ZIP 文件以启动系统。")
else:
    # 候选人简历上传区
    st.subheader("📝 候选人简历解析")
    resume_file = st.file_uploader("支持 PDF 或 DOCX 格式", type=["pdf", "docx"])

    if resume_file:
        with st.spinner("AI 正在解析简历并执行深度对齐..."):
            # 1. 提取简历文本
            resume_text = get_text_from_file(resume_file)
            model = load_model()
            
            # 2. 简历向量化
            resume_embedding = model.encode([resume_text])[0]
            
            # 3. 计算余弦相似度
            job_embeddings = np.stack(job_library_df['embeddings'].values)
            similarities = cosine_similarity([resume_embedding], job_embeddings)[0]
            
            job_library_df['match_score'] = similarities
            results_df = job_library_df.sort_values(by='match_score', ascending=False)
            
            # 4. 获取最优匹配
            best_job = results_df.iloc[0]
            top_score = round(best_job['match_score'] * 100, 1)

            # --- 结果展示区 ---
            st.markdown("---")
            
            # 顶部核心指标
            m_col1, m_col2, m_col3 = st.columns(3)
            with m_col1:
                st.metric("核心匹配度", f"{top_score}%")
            with m_col2:
                st.metric("推荐岗位", best_job['filename'].split('.')[0])
            with m_col3:
                status = "高度匹配" if top_score > 75 else "中度匹配" if top_score > 50 else "建议筛选"
                st.write(f"**评估结论：** \n### {status}")

            # 详细诊断 Tabs
            tab1, tab2, tab3 = st.tabs(["📊 岗位对齐排行", "🔍 技能缺口诊断", "📄 简历关键词抽取"])

            with tab1:
                # Plotly 交互式条形图
                plot_df = results_df.head(8).copy()
                plot_df['Display Name'] = plot_df['filename'].apply(lambda x: x[:15] + '...')
                fig = px.bar(
                    plot_df, x='match_score', y='Display Name', 
                    orientation='h', color='match_score',
                    color_continuous_scale='GnBu',
                    labels={'match_score': '匹配得分', 'Display Name': '岗位名称'},
                    title="Top 8 岗位匹配分布图"
                )
                fig.update_layout(yaxis={'categoryorder':'total ascending'})
                st.plotly_chart(fig, use_container_width=True)

            with tab2:
                st.subheader("🚩 关键技能差距分析")
                # 简单的词袋对比逻辑
                resume_words = set(resume_text.lower().split())
                job_words = set(best_job['text'].lower().split())
                missing_skills = list(job_words - resume_words)
                
                if missing_skills:
                    cols = st.columns(2)
                    # 过滤掉一些极短的无意义词
                    filtered_gaps = [w for w in missing_skills if len(w) > 3][:10]
                    for i, skill in enumerate(filtered_gaps):
                        cols[i%2].warning(f"缺少关键词: **{skill}**")
                else:
                    st.success("候选人技能与岗位需求高度对齐！")

            with tab3:
                # 关键词提取 (TF-IDF)
                vectorizer = TfidfVectorizer(stop_words='english', max_features=12)
                vectorizer.fit_transform([resume_text])
                keywords = vectorizer.get_feature_names_out()
                
                st.write("从该简历中提取出的 12 个核心专业标签：")
                st.info(" | ".join([f"#{kw}" for kw in keywords]))

            st.balloons()