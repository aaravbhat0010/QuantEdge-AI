import sys
import json
import streamlit as st
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]

sys.path.insert(0, str(ROOT / "src" / "rag"))

from agent_v3 import run_agent


def render_research_agent():

    st.header("AI Research Agent")

    st.caption(
        "Local financial intelligence powered by "
        "Qwen3-8B and NVIDIA Jetson Thor"
    )

    a, b, c = st.columns(3)

    a.metric("Language Model", "Qwen3-8B")
    b.metric("Inference Engine", "vLLM")
    c.metric("Companies Covered", "50")

    st.info(
        "Historical research data: 2016–2023. "
        "Ask about a company and an exact historical date."
    )

    with st.expander("How our AI agent works"):
        st.graphviz_chart("""
        digraph {
            rankdir=LR;
            node [shape=box];
            User -> Qwen;
            Qwen -> Python;
            Python -> DuckDB;
            DuckDB -> Analysis;
            Analysis -> Answer;
            Qwen [label="Qwen + vLLM"];
            Python [label="Retrieval Tool"];
            Analysis [label="Qwen + vLLM"];
        }
        """)

    if "research_messages" not in st.session_state:
        st.session_state.research_messages = []

    if st.button("Clear conversation"):
        st.session_state.research_messages = []
        st.rerun()

    with st.expander("Example questions"):
        st.markdown("""
- Analyze NVIDIA on December 14, 2023.
- How was Apple performing on June 15, 2022?
- Analyze Microsoft on March 15, 2023.
- What was Tesla's historical forecast on June 1, 2023?
        """)

    # Display previous conversation messages
    for message in st.session_state.research_messages:

        with st.chat_message(message["role"]):

            st.markdown(message["content"])

            if "latency" in message:
                st.caption(
                    f"Response time: {message['latency']:.2f}s"
                )

            if "context" in message:
                with st.expander("Retrieved financial evidence"):
                    st.json(message["context"])

    # Accept new questions
    question = st.chat_input(
        "Ask QuantEdge AI a financial question..."
    )

    if question:

        st.session_state.research_messages.append({
            "role": "user",
            "content": question
        })

        with st.chat_message("user"):
            st.markdown(question)

        with st.chat_message("assistant"):

            try:

                with st.spinner(
                    "Retrieving and analyzing financial data..."
                ):
                    result = run_agent(question)

                evidence = json.loads(json.dumps(
                    result["context"], default=str
                ))

                st.markdown(result["answer"])

                st.caption(
                    f"Response time: "
                    f"{result['latency_seconds']:.2f}s"
                )

                with st.expander("Retrieved financial evidence"):
                    st.json(evidence)

                st.session_state.research_messages.append({
                    "role": "assistant",
                    "content": result["answer"],
                    "latency": result["latency_seconds"],
                    "context": evidence
                })

            except Exception as error:
                st.error(f"Unable to complete analysis: {error}")

    st.caption(
        "Historical research only. "
        "AI-generated responses may contain errors."
    )
