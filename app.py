
import os
import uuid
from pathlib import Path
from datetime import datetime

import streamlit as st
from dotenv import load_dotenv

from crewai import Agent, Task, Crew, Process, LLM
from crewai_tools import SerperDevTool, FileWriterTool


# --------------------------------------------------
# 1. ENVIRONMENT CONFIGURATION
# --------------------------------------------------

load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY")
SERPER_API_KEY = os.getenv("SERPER_API_KEY")

st.set_page_config(
    page_title="Customer Support AI",
    page_icon="✦",
    layout="wide"
)


# --------------------------------------------------
# 2. PREMIUM UI DESIGN
# --------------------------------------------------

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'DM Sans', sans-serif;
}

.stApp {
    background: #101722;
    color: #F4F5F7;
}

.block-container {
    max-width: 1100px;
    padding-top: 2.5rem;
}

.hero {
    background: linear-gradient(135deg, #1C2939, #26394A);
    border: 1px solid #3A4A5D;
    border-radius: 20px;
    padding: 32px;
    margin-bottom: 28px;
}

.eyebrow {
    color: #D5B77A;
    font-size: 12px;
    font-weight: 700;
    letter-spacing: 2px;
    text-transform: uppercase;
}

.hero h1 {
    color: white;
    font-size: 36px;
    margin: 12px 0;
}

.hero p {
    color: #C0CBD7;
    font-size: 15px;
}

.section-title {
    color: #E9D5A5;
    font-size: 18px;
    font-weight: 600;
    margin: 22px 0 12px;
}

.stTextArea textarea {
    background: #1B2735 !important;
    color: #FFFFFF !important;
    border: 1px solid #52647A !important;
    border-radius: 12px !important;
    caret-color: white !important;
}

.stTextArea textarea::placeholder {
    color: #AAB7C6 !important;
    opacity: 1 !important;
}

.stButton button {
    background: #D5B77A;
    color: #17202B;
    border: none;
    border-radius: 10px;
    min-height: 45px;
    font-weight: 700;
}

.stButton button:hover {
    background: #E6CC98;
    color: #17202B;
}

div[data-testid="stVerticalBlockBorderWrapper"] {
    background: #192432;
    border: 1px solid #354457;
    border-radius: 16px;
    padding: 16px;
}

.answer-heading {
    color: #E9D5A5;
    font-size: 18px;
    font-weight: 700;
}

.footer {
    color: #8290A0;
    text-align: center;
    font-size: 12px;
    margin-top: 40px;
}
</style>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 3. APPLICATION HEADER
# --------------------------------------------------

st.markdown("""
<div class="hero">
    <div class="eyebrow">Intelligent Customer Experience</div>
    <h1>Customer Support AI</h1>
    <p>Three intelligent agents. Two perspectives.
    One seamless support experience.</p>
</div>
""", unsafe_allow_html=True)


# --------------------------------------------------
# 4. API KEY VALIDATION
# --------------------------------------------------

if not OPENAI_API_KEY or not SERPER_API_KEY:
    st.error("API keys are missing. Please check your .env file.")
    st.stop()


# --------------------------------------------------
# 5. USER QUERY
# --------------------------------------------------

st.markdown(
    '<div class="section-title">How can we help you today?</div>',
    unsafe_allow_html=True
)

with st.container(border=True):

    query = st.text_area(
        "Enter your question",
        placeholder="Type your customer support question here...",
        height=120,
        label_visibility="collapsed"
    )

    submit = st.button(
        "Submit Query  →",
        use_container_width=True
    )


# --------------------------------------------------
# 6. RESPONSE DISPLAY
# --------------------------------------------------

st.markdown(
    '<div class="section-title">Response Centre</div>',
    unsafe_allow_html=True
)

col1, col2 = st.columns(2)

with col1:
    with st.container(border=True):
        st.markdown(
            '<div class="answer-heading">Assistant</div>',
            unsafe_allow_html=True
        )
        st.caption("Knowledge-based response")
        st.session_state.setdefault("answer1", "")

        if st.session_state.answer1:
            st.markdown(st.session_state.answer1)
        else:
            st.info("Your first agent's response will appear here.")

with col2:
    with st.container(border=True):
        st.markdown(
            '<div class="answer-heading">Web Search Assistant</div>',
            unsafe_allow_html=True
        )
        st.caption("Web-supported response")
        st.session_state.setdefault("answer2", "")

        if st.session_state.answer2:
            st.markdown(st.session_state.answer2)
        else:
            st.info("Your second agent's response will appear here.")


# --------------------------------------------------
# 7. THREE-AGENT WORKFLOW
# --------------------------------------------------

if submit:

    if not query.strip():
        st.warning("Please enter a question.")
        st.stop()

    st.session_state.answer1 = ""
    st.session_state.answer2 = ""

    output_folder = Path("support_records")
    output_folder.mkdir(exist_ok=True)

    file_name = (
        f"support_record_{datetime.now():%Y%m%d_%H%M%S}_"
        f"{uuid.uuid4().hex[:6]}.txt"
    )

    try:
        llm = LLM(
            model="openai/gpt-4o-mini",
            api_key=OPENAI_API_KEY
        )

        # Web search tool
        search_tool = SerperDevTool(
            api_key=SERPER_API_KEY
        )

        # File writing tool
        file_tool = FileWriterTool(
            base_dir=str(output_folder.resolve())
        )

        # AGENT 1: ASSISTANT
        assistant = Agent(
            role="Customer Support Assistant",
            goal="Answer customer questions clearly using your own knowledge.",
            backstory=(
                "You are a professional customer support assistant. "
                "You provide direct, helpful and easy-to-understand answers."
            ),
            llm=llm,
            verbose=True
        )

        # AGENT 2: WEB SEARCH ASSISTANT
        web_assistant = Agent(
            role="Web Search Assistant",
            goal="Find current and relevant information from the internet.",
            backstory=(
                "You are a web research specialist. "
                "You search reliable online sources and prepare "
                "accurate answers based on the search results."
            ),
            tools=[search_tool],
            llm=llm,
            verbose=True
        )

        # AGENT 3: ENTRY AGENT
        entry_agent = Agent(
            role="Customer Support Record Manager",
            goal="Save the original query and both agent responses into a text file.",
            backstory=(
                "You are responsible for maintaining customer support "
                "records. You must preserve the query and both answers."
            ),
            tools=[file_tool],
            llm=llm,
            verbose=True
        )

        # TASK 1: ASSISTANT
        assistant_task = Task(
            description=(
                "Answer the following customer question using your own "
                "knowledge. Do not use web search.\n\n"
                f"CUSTOMER QUESTION:\n{query}"
            ),
            expected_output=(
                "A clear, complete and professional customer support answer."
            ),
            agent=assistant
        )

        # TASK 2: WEB SEARCH ASSISTANT
        web_task = Task(
            description=(
                "Search the internet for the following customer question. "
                "Use the search tool and prepare an answer based on "
                "the information found.\n\n"
                f"CUSTOMER QUESTION:\n{query}"
            ),
            expected_output=(
                "A separate answer based on web search findings. "
                "Mention sources or URLs when available."
            ),
            agent=web_assistant
        )

        # TASK 3: ENTRY AGENT
        entry_task = Task(
            description=(
                "Create a customer support record using FileWriterTool.\n\n"
                f"Original customer question:\n{query}\n\n"
                "Use the outputs from the first two tasks.\n"
                "Save the original question, Assistant answer and "
                "Web Search Assistant answer.\n\n"
                f"Save the file using this exact filename: {file_name}\n"
                "Use the current directory (.). The tool base directory "
                "is already support_records. Do not create another folder.\n"
                "Do not change the filename."
            ),
            expected_output=(
                "Confirmation that the customer support record "
                "was saved successfully."
            ),
            agent=entry_agent,
            context=[assistant_task, web_task]
        )

        # SEQUENTIAL CREW
        crew = Crew(
            agents=[
                assistant,
                web_assistant,
                entry_agent
            ],
            tasks=[
                assistant_task,
                web_task,
                entry_task
            ],
            process=Process.sequential,
            verbose=True
        )

        with st.spinner(
            "Our AI agents are processing your question..."
        ):
            crew.kickoff()

        # Get the first two task outputs
        answer1 = str(assistant_task.output.raw)
        answer2 = str(web_task.output.raw)

        # Verify the expected file
        # FileWriterTool already uses support_records as base_dir.
        saved_file = output_folder / file_name

        # Fallback: if the agent did not create the expected filename,
        # use the Entry Agent's final task output to create the record.
        if not saved_file.exists():

            agent_record = str(entry_task.output.raw)

            if not agent_record.strip():
                raise RuntimeError(
                    "Entry Agent returned no record content."
                )

            file_tool.run(
                filename=file_name,
                content=agent_record,
                directory=".",
                overwrite=True
            )

        # Final file verification
        if not saved_file.exists():
            raise RuntimeError(
                "The support record could not be created in support_records."
            )

        # Store answers for display
        st.session_state.answer1 = answer1
        st.session_state.answer2 = answer2

        st.success("All three agents completed successfully!")

        st.markdown("### Customer Support Record")
        st.caption(f"Saved file: {file_name}")

        with open(saved_file, "rb") as file:
            st.download_button(
                label="Download Support Record",
                data=file,
                file_name=file_name,
                mime="text/plain",
                use_container_width=True
            )

        st.rerun()

    except Exception as error:
        st.error(f"Application error: {error}")


# --------------------------------------------------
# 8. FOOTER
# --------------------------------------------------

st.markdown("""
<div class="footer">
    CUSTOMER SUPPORT AI · POWERED BY CREWAI
</div>
""", unsafe_allow_html=True)
