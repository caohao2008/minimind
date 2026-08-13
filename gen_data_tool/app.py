import json
from concurrent.futures import ThreadPoolExecutor

import streamlit as st

from local_model import load_local_model, local_generate
from zhipu_api import glm_generate
from data_store import load_annotated, add_annotation, export_dpo, clear_annotated

st.set_page_config(page_title="DPO数据标注工具", layout="wide", initial_sidebar_state="expanded")

st.markdown("""
<style>
    .stApp { font-size: 18px; }
    .stButton button {
        height: 3em !important;
        font-size: 18px !important;
        border-radius: 10px !important;
        font-weight: bold !important;
    }
    .big-font { font-size: 20px !important; }
    .answer-box {
        border: 1px solid #ddd;
        border-radius: 12px;
        padding: 16px;
        min-height: 200px;
        background-color: #fafafa;
        white-space: pre-wrap;
        word-wrap: break-word;
    }
    .answer-label {
        font-size: 18px;
        font-weight: bold;
        margin-bottom: 8px;
    }
    .record-card {
        border: 1px solid #e0e0e0;
        border-radius: 8px;
        padding: 12px;
        margin: 8px 0;
        background-color: #f9f9f9;
    }
</style>
""", unsafe_allow_html=True)


@st.cache_resource
def get_local_model(weight, hidden_size, num_hidden_layers, use_moe):
    return load_local_model(weight, hidden_size, num_hidden_layers, use_moe)


def main():
    st.title("DPO 数据标注工具")
    st.markdown("输入提示词，同时调用本地模型和智谱大模型生成回答，标注 chosen/rejected 后导出为 DPO 训练数据。")

    with st.sidebar:
        st.header("配置")
        api_key = st.text_input("智谱 API Key", type="password", help="在 https://open.bigmodel.cn 获取")
        weight = st.selectbox("本地权重", ["full_sft", "pretrain", "rlhf", "reason"], index=0)
        hidden_size = st.selectbox("模型维度", [512, 768, 1024], index=1)
        num_hidden_layers = st.selectbox("层数", [6, 8, 12, 16], index=1)
        use_moe = st.checkbox("使用 MoE", value=False)
        max_new_tokens = st.slider("最大生成长度", 128, 1024, 256, step=64)
        temperature = st.slider("温度", 0.1, 1.5, 0.85, step=0.05)

        st.markdown("---")
        if st.button("重新加载模型", use_container_width=True):
            st.cache_resource.clear()
            st.rerun()

    if "annotated" not in st.session_state:
        st.session_state.annotated = load_annotated()
    if "answer_a" not in st.session_state:
        st.session_state.answer_a = None
    if "answer_b" not in st.session_state:
        st.session_state.answer_b = None
    if "current_prompt" not in st.session_state:
        st.session_state.current_prompt = ""
    if "generating" not in st.session_state:
        st.session_state.generating = False

    col_input, col_btn = st.columns([4, 1])
    with col_input:
        prompt = st.text_area("请输入提示词", height=100, key="prompt_input",
                              value=st.session_state.current_prompt)
    with col_btn:
        st.write("")
        st.write("")
        generate_btn = st.button("生成对比回答", type="primary", use_container_width=True,
                                 disabled=st.session_state.generating)

    if generate_btn and prompt.strip():
        st.session_state.generating = True
        st.session_state.current_prompt = prompt.strip()
        st.session_state.answer_a = None
        st.session_state.answer_b = None

        try:
            model, tokenizer = get_local_model(weight, hidden_size, num_hidden_layers, use_moe)
        except Exception as e:
            st.error(f"本地模型加载失败: {e}")
            st.session_state.generating = False
            return

        with st.spinner("正在并发生成两个回答，请稍候（CPU 上可能需要 15-60 秒）..."):
            with ThreadPoolExecutor(max_workers=2) as executor:
                future_a = executor.submit(
                    local_generate, model, tokenizer, prompt.strip(),
                    max_new_tokens, temperature
                )
                future_b = executor.submit(
                    glm_generate, prompt.strip(), api_key,
                    "glm-4-flash", max_new_tokens, temperature
                )
                st.session_state.answer_a = future_a.result()
                st.session_state.answer_b = future_b.result()

        st.session_state.generating = False
        st.rerun()

    if st.session_state.answer_a is not None or st.session_state.answer_b is not None:
        st.markdown("### 生成结果对比")
        col_a, col_b = st.columns(2)

        with col_a:
            st.markdown('<div class="answer-label">回答 A（本地模型）</div>',
                        unsafe_allow_html=True)
            answer_a = st.session_state.answer_a or "[生成失败或为空]"
            st.markdown(f'<div class="answer-box">{answer_a}</div>',
                        unsafe_allow_html=True)
            if st.button("选 A 为 chosen", key="pick_a", use_container_width=True):
                chosen = st.session_state.answer_a or ""
                rejected = st.session_state.answer_b or ""
                add_annotation(st.session_state.current_prompt, chosen, rejected)
                st.session_state.annotated = load_annotated()
                st.session_state.answer_a = None
                st.session_state.answer_b = None
                st.success("已保存！已标注数据更新成功。")
                st.rerun()

        with col_b:
            st.markdown('<div class="answer-label">回答 B（智谱 GLM）</div>',
                        unsafe_allow_html=True)
            answer_b = st.session_state.answer_b or "[生成失败或为空]"
            st.markdown(f'<div class="answer-box">{answer_b}</div>',
                        unsafe_allow_html=True)
            if st.button("选 B 为 chosen", key="pick_b", use_container_width=True):
                chosen = st.session_state.answer_b or ""
                rejected = st.session_state.answer_a or ""
                add_annotation(st.session_state.current_prompt, chosen, rejected)
                st.session_state.annotated = load_annotated()
                st.session_state.answer_a = None
                st.session_state.answer_b = None
                st.success("已保存！已标注数据更新成功。")
                st.rerun()

        st.markdown("---")

    st.markdown(f"### 已标注列表（{len(st.session_state.annotated)} 条）")

    col_export, col_clear = st.columns([3, 1])
    with col_export:
        if st.session_state.annotated:
            export_text = export_dpo(st.session_state.annotated)
            st.download_button(
                "导出 dpo.jsonl",
                data=export_text.encode("utf-8"),
                file_name="dpo.jsonl",
                mime="application/json",
                use_container_width=True
            )
        else:
            st.info("暂无标注数据")
    with col_clear:
        if st.session_state.annotated:
            if st.button("清空全部", use_container_width=True):
                clear_annotated()
                st.session_state.annotated = []
                st.rerun()

    for i, record in enumerate(reversed(st.session_state.annotated)):
        with st.expander(f"第 {len(st.session_state.annotated) - i} 条"):
            chosen_text = record["chosen"][1]["content"] if len(record["chosen"]) > 1 else ""
            rejected_text = record["rejected"][1]["content"] if len(record["rejected"]) > 1 else ""
            prompt_text = record["chosen"][0]["content"] if record["chosen"] else ""

            st.markdown(f"**提示词：** {prompt_text}")
            st.markdown(f"**✅ Chosen：** {chosen_text[:200]}{'...' if len(chosen_text) > 200 else ''}")
            st.markdown(f"**❌ Rejected：** {rejected_text[:200]}{'...' if len(rejected_text) > 200 else ''}")


if __name__ == "__main__":
    main()
