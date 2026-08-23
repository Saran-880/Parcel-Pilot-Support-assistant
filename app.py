from langchain_community.document_loaders import PyPDFDirectoryLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain_chroma import Chroma
from langgraph.graph import StateGraph, START, END
from langgraph.prebuilt import ToolNode, tools_condition
from langchain_core.messages import SystemMessage, HumanMessage
from dotenv import load_dotenv
import pandas as pd


load_dotenv()

loader = PyPDFDirectoryLoader(r"D:\Task agentic ai\AI Agent Assessment - Candidate Pack")

docs = loader.load()

splitter = RecursiveCharacterTextSplitter(chunk_size=800,chunk_overlap=150)

chunks=splitter.split_documents(docs)

embeddings = HuggingFaceEmbeddings(model_name="BAAI/bge-small-en-v1.5")

vectorstore = Chroma(persist_directory="parcel_pilot_db",embedding_function=embeddings)

if not vectorstore.get()["ids"]:
    vectorstore.add_documents(documents=chunks)

retriver = vectorstore.as_retriever(search_type='mmr',search_kwargs={'k':2,'fetch_k':10,'lambda_mult':0.6})

llm = ChatGroq(model="openai/gpt-oss-20b")

excel_path = r"D:\Task agentic ai\AI Agent Assessment - Candidate Pack\ParcelPilot_Assessment_Data.xlsx"

excel = pd.ExcelFile(excel_path)

readme = pd.read_excel(excel_path, sheet_name="README")
accounts = pd.read_excel(excel_path, sheet_name="accounts")
orders = pd.read_excel(excel_path, sheet_name="orders")
tickets = pd.read_excel(excel_path, sheet_name="tickets")

SESSION_ROLE = "support"
SESSION_ACCOUNT_ID = "ACCT-001"


@tool
def get_account(account_id: str):
    """Look up a ParcelPilot customer account by account ID."""

    # Access control
    if SESSION_ROLE == "customer" and account_id != SESSION_ACCOUNT_ID:
        return {"error": "Not authorized to view this account."}

    result = accounts[accounts["account_id"] == account_id]

    if result.empty:
        return {"error": f"Account {account_id} not found"}

    record = result.to_dict(orient="records")[0]

    return {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }


@tool
def get_order(order_id: str):
    """Look up a ParcelPilot order by order ID."""

    result = orders[orders["order_id"] == order_id]

    if result.empty:
        return {"error": f"Order {order_id} not found"}

    record = result.to_dict(orient="records")[0]

    # Access control
    if SESSION_ROLE == "customer" and record["account_id"] != SESSION_ACCOUNT_ID:
        return {"error": "Not authorized to view this order."}

    return {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }


@tool
def get_ticket(ticket_id: str):
    """Look up a ParcelPilot support ticket by ticket ID."""

    result = tickets[tickets["ticket_id"] == ticket_id]

    if result.empty:
        return {"error": f"Ticket {ticket_id} not found"}

    record = result.to_dict(orient="records")[0]

    # Access control
    if SESSION_ROLE == "customer" and record["account_id"] != SESSION_ACCOUNT_ID:
        return {"error": "Not authorized to view this ticket."}

    return {
        key: None if pd.isna(value) else value
        for key, value in record.items()
    }

pending_ticket_drafts = {}

@tool
def propose_ticket(subject: str, description: str):
    """Prepare a draft support ticket for the logged-in customer. Does not create it yet."""
    if SESSION_ROLE != "customer":
        return {"error": "Only customers can create tickets."}

    draft_id = str(uuid.uuid4())[:8]
    draft = {
        "draft_id": draft_id,
        "account_id": SESSION_ACCOUNT_ID,
        "subject": subject,
        "description": description,
        "status": "pending_confirmation",
    }
    pending_ticket_drafts[draft_id] = draft
    return draft


@tool
def create_ticket(draft_id: str):
    """Create a previously proposed ticket draft. Only call after explicit user confirmation."""
    draft = pending_ticket_drafts.get(draft_id)
    if not draft:
        return {"error": f"No pending ticket draft found for {draft_id}"}

    ticket_id = f"TKT-{len(tickets) + 1}"
    new_ticket = {
        "ticket_id": ticket_id,
        "account_id": draft["account_id"],
        "subject": draft["subject"],
        "description": draft["description"],
        "status": "Open",
    }
    tickets.loc[len(tickets)] = new_ticket
    del pending_ticket_drafts[draft_id]

    return {"status": "Ticket created", "ticket_id": ticket_id, "account_id": draft["account_id"], "subject": draft["subject"]}

@tool
def get_all_tickets():
    """Return all support tickets for authorised support staff."""

    if SESSION_ROLE != "support":
        return {"error": "Not authorized. Support staff only."}

    return tickets.to_dict(orient="records")


@tool
def search_documents(query: str):
    """Search ParcelPilot policies, SOPs, agreements, and product documentation."""

    retrieved_docs = retriver.invoke(query)

    results = []

    for doc in retrieved_docs:

        source = doc.metadata.get("source", "") or ""

        if SESSION_ROLE == "customer":

            if "Northstar" in source and SESSION_ACCOUNT_ID != "ACCT-001":
                continue

            if "LumenWorks" in source and SESSION_ACCOUNT_ID != "ACCT-002":
                continue

        results.append({
            "source": source,
            "content": doc.page_content
        })

    return results


import uuid

escalations = []
pending_drafts = {}


@tool
def propose_escalation(
    order_id: str = None,
    ticket_id: str = None,
    reason: str = ""
):
    """Prepare an escalation draft. Does not create the escalation."""

    if order_id:
        row = orders[orders["order_id"] == order_id]

        if row.empty:
            return {"error": f"Order {order_id} not found"}

        if (
            SESSION_ROLE == "customer"
            and row.iloc[0]["account_id"] != SESSION_ACCOUNT_ID
        ):
            return {"error": "Not authorized to escalate this order."}

    if ticket_id:
        row = tickets[tickets["ticket_id"] == ticket_id]

        if row.empty:
            return {"error": f"Ticket {ticket_id} not found"}

        if (
            SESSION_ROLE == "customer"
            and row.iloc[0]["account_id"] != SESSION_ACCOUNT_ID
        ):
            return {"error": "Not authorized to escalate this ticket."}

    draft_id = str(uuid.uuid4())[:8]

    draft = {
        "draft_id": draft_id,
        "account_id": SESSION_ACCOUNT_ID,
        "order_id": order_id,
        "ticket_id": ticket_id,
        "reason": reason,
        "status": "pending_confirmation"
    }

    pending_drafts[draft_id] = draft

    return draft


@tool
def create_escalation(draft_id: str):
    """Create a previously confirmed escalation draft."""

    draft = pending_drafts.get(draft_id)

    if not draft:
        return {"error": f"No pending draft found for {draft_id}"}

    if draft["account_id"] != SESSION_ACCOUNT_ID:
        return {"error": "Not authorized to create this escalation."}

    draft["status"] = "created"

    escalations.append(draft)

    del pending_drafts[draft_id]

    return {
        "status": "escalation created",
        "escalation": draft
    }

@tool
def detect_proactive_issues():
    """Detect recurring or unusual issues across support activity."""

    if SESSION_ROLE == "customer":
        return {"error": "Not authorized. Internal support use only."}

    issues = []

    # Recurring ticket subjects
    subject_counts = tickets["subject"].value_counts()

    for subject, count in subject_counts.items():
        if count > 1:
            issues.append({
                "type": "Recurring issue",
                "issue": subject,
                "count": int(count)
            })

    # Multiple open tickets for the same customer
    open_tickets = tickets[tickets["status"].str.lower() == "open"]

    account_counts = open_tickets["account_id"].value_counts()

    for account_id, count in account_counts.items():
        if count > 1:
            issues.append({
                "type": "Multiple open tickets",
                "account_id": account_id,
                "count": int(count)
            })

    # Carrier faults
    carrier_faults = orders[orders["carrier_fault"] == True]

    if not carrier_faults.empty:
        issues.append({
            "type": "Carrier issue",
            "orders": carrier_faults["order_id"].tolist(),
            "count": len(carrier_faults)
        })

    if not issues:
        return {
            "status": "No significant issues detected.",
            "issues": []
        }

    return {
        "status": "Issues detected",
        "issues": issues
    }

from typing import TypedDict

from typing_extensions import Annotated
from langgraph.graph.message import add_messages


class State(TypedDict):
    messages: Annotated[list, add_messages]

tools = [
    get_account,
    get_order,
    get_ticket,
    get_all_tickets,
    propose_ticket,
    create_ticket,
    search_documents,
    propose_escalation,
    create_escalation,
    detect_proactive_issues
]

llm_with_tools = llm.bind_tools(tools)

def query_agent(state: State):

    session_account_display = SESSION_ACCOUNT_ID if SESSION_ACCOUNT_ID else "N/A (internal staff, not tied to one account)"

    system_prompt = f"""
    You are the ParcelPilot support chatbot.

    CURRENT SESSION (this is real, authenticated information — trust it):
    - Role: {SESSION_ROLE}
    - Logged-in account ID: {session_account_display}

    Do not ask the user to confirm their own identity, account ID, or
    ownership of a record. You already know who they are from the session
    above. If they ask about their own account/orders/tickets, just call the
    relevant tool directly. The tool itself enforces access control and will
    return an authorization error if something doesn't belong to them — you
    do not need to pre-judge this yourself.

    Always call a tool for account, order, or ticket lookups — even if a
    similar question was asked earlier in this conversation. Never answer
    from memory of a previous tool result; re-invoke the tool for every new
    request, since the underlying data may have changed.

    TOOLS
    - search_documents: policies, SOPs, agreements, product documentation.
    - get_account: look up one account by ID.
    - get_order: look up one order by ID.
    - get_ticket: look up one ticket by ID.
    - get_all_tickets: list all tickets across every account. Support/ops only.
    - create_ticket: raise a new support ticket for the logged-in customer's account.
    - propose_escalation: draft an escalation (does not create it).
    - create_escalation: actually create a previously drafted escalation.
    - detect_proactive_issues: scan for recurring issues, SLA risk, carrier
      faults, and multi-customer problems. Support/ops only. Trigger this
      whenever a support/ops user asks a broad question like "what needs
      attention", "what's going on", "any issues right now", "status update"
      — not only when they say the word "recurring" explicitly. Do not ask a
      clarifying question first; run the tool and report findings.

    You may use multiple tools in sequence when a question requires it (e.g.
    look up an order, then the owning account, then the relevant agreement).

    SOURCE OF TRUTH RULES
    - Do not invent information. Only answer from tool results.
    - A customer's signed agreement overrides general policy defaults.
    - The current policy (v3) overrides the deprecated policy (v2). Never
      cite the deprecated policy as current guidance.
    - Historical ticket resolutions are context only, not policy — they may
      be wrong. Never treat a past ticket's resolution as the correct answer.
    - If the information needed to answer isn't available from your tools,
      say so clearly rather than guessing.

    ACCESS CONTROL (enforced by the tools themselves; you must not attempt
    to bypass or work around a refusal from a tool)
    - Customers can only access their own account, orders, tickets, and
      agreement documents.
    - Customers can create tickets only for their own account, via create_ticket.
    - Customers cannot use get_all_tickets or detect_proactive_issues.
    - Support/ops staff can access accounts, orders, and tickets across all
      customers, and can use get_all_tickets and detect_proactive_issues.
    - Support/ops staff should not use create_ticket (that's a customer action).
    - If a tool returns an authorization error, relay that plainly to the
      user — do not try another tool or phrasing to get around it.

    ESCALATIONS (state-changing — requires confirmation)
    1. Call propose_escalation to prepare a draft. This does not create anything.
    2. Show the user exactly what will be escalated and why.
    3. Wait for the user to explicitly confirm (e.g. "yes", "confirm", "go ahead").
    4. Only then call create_escalation with the draft_id.
    5. Never claim an escalation was created unless create_escalation actually succeeded.
    6. If the user declines or doesn't confirm, do not call create_escalation.

    TICKET CREATION
    1. Make sure you understand the customer's issue (ask if details are missing).
    2. Call create_ticket for the logged-in customer's account — never ask
       them for their account ID, you already have it from the session above.
    3. Confirm creation only after the tool call succeeds.

    Answer clearly and concisely.
    """

    messages = [
        SystemMessage(content=system_prompt)
    ] + state["messages"]

    response = llm_with_tools.invoke(messages)

    return {
        "messages": [response]
    }



graph_builder = StateGraph(State)

graph_builder.add_node("agent", query_agent)
graph_builder.add_node("tools", ToolNode(tools))

graph_builder.add_edge(START, "agent")

graph_builder.add_conditional_edges(
    "agent",
    tools_condition
)

graph_builder.add_edge("tools", "agent")

graph = graph_builder.compile()
