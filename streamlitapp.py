import streamlit as st
from langchain_core.messages import HumanMessage, AIMessage, ToolMessage

import app  

st.set_page_config(page_title="ParcelPilot Support Assistant", layout="wide")

st.sidebar.title("ParcelPilot")
st.sidebar.caption("Mocked session — switch identity to test access control")

role = st.sidebar.selectbox(
    "Logged in as",
    options=["customer", "support"],
    format_func=lambda r: "Customer" if r == "customer" else "Support / Ops Staff",
)

account_options = {
    "ACCT-001": "Northstar Logistics",
    "ACCT-002": "LumenWorks",
    "ACCT-003": "Beacon Retail",
    "ACCT-004": "Axis Labs",
}

if role == "customer":
    account_id = st.sidebar.selectbox(
        "Account",
        options=list(account_options.keys()),
        format_func=lambda a: f"{a} — {account_options[a]}",
    )
else:
    account_id = None
    st.sidebar.info("Support staff can view all accounts.")

current_identity = (role, account_id)

if "messages" not in st.session_state:
    st.session_state.messages = []
    st.session_state.identity = current_identity

if st.session_state.identity != current_identity:
    st.session_state.messages = []
    st.session_state.identity = current_identity

app.SESSION_ROLE = role
app.SESSION_ACCOUNT_ID = account_id

st.sidebar.divider()
if st.sidebar.button("Reset conversation"):
    st.session_state.messages = []
    st.rerun()

st.title("ParcelPilot Support Assistant")
st.caption(
    f"Session: **{role}**"
    + (f" · Account: **{account_id} ({account_options[account_id]})**" if account_id else "")
)

TOOL_LABELS = {
    "get_account": "🗂️ get_account — Account lookup",
    "get_order": "📦 get_order — Order lookup",
    "get_ticket": "🎫 get_ticket — Ticket lookup",
    "get_all_tickets": "📋 get_all_tickets — Full ticket list (internal)",
    "create_ticket": "🆕 create_ticket — Ticket creation",
    "search_documents": "📄 search_documents — Policy/agreement search",
    "propose_escalation": "📝 propose_escalation — Draft escalation",
    "create_escalation": "🚨 create_escalation — Escalation created",
    "detect_proactive_issues": "🔍 detect_proactive_issues — Proactive scan",
}

TOOL_BADGE_CSS = """
<style>
.tool-badge {
    display: inline-block;
    background-color: #1f2b3a;
    color: #7fd0ff;
    border: 1px solid #2f6690;
    border-radius: 6px;
    padding: 3px 10px;
    margin: 4px 4px 4px 0;
    font-size: 0.82rem;
    font-family: monospace;
}
</style>
"""
st.markdown(TOOL_BADGE_CSS, unsafe_allow_html=True)


def render_tool_badges(tool_calls):
    """Render a clearly visible row of badges showing which tool(s) fired,
    with their arguments — this is the direct answer to the requirement
    that the interface show which tool is being used."""
    badges_html = ""
    for call in tool_calls:
        label = TOOL_LABELS.get(call["name"], call["name"])
        args = call.get("args", {})
        args_str = ", ".join(f"{k}={v}" for k, v in args.items()) if args else "no args"
        badges_html += f'<span class="tool-badge">🔧 {label} ({args_str})</span>'
    st.markdown(badges_html, unsafe_allow_html=True)


def render_history():
    for msg in st.session_state.messages:
        if isinstance(msg, HumanMessage):
            with st.chat_message("user"):
                st.markdown(msg.content)

        elif isinstance(msg, AIMessage):
            if getattr(msg, "tool_calls", None):
                render_tool_badges(msg.tool_calls)
            if msg.content:
                with st.chat_message("assistant"):
                    st.markdown(msg.content)

        elif isinstance(msg, ToolMessage):
            tool_label = TOOL_LABELS.get(msg.name, msg.name)
            with st.expander(f"↳ Result from {tool_label}", expanded=False):
                st.code(msg.content, language="json")


render_history()

# ---------------------------------------------------------------------------
# Chat input
# ---------------------------------------------------------------------------
user_input = st.chat_input("Ask about an order, policy, or account...")

if user_input:
    st.session_state.messages.append(HumanMessage(content=user_input))

    with st.chat_message("user"):
        st.markdown(user_input)

    with st.spinner("Thinking..."):
        try:
            result = app.graph.invoke({"messages": st.session_state.messages})
            st.session_state.messages = result["messages"]
        except Exception as e:
            st.error(f"Something went wrong: {e}")
            st.stop()

    st.rerun()