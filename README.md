PARCELPILOT SUPPORT ASSISTANT

An AI-powered support chatbot for ParcelPilot, a B2B logistics platform. Built as part of the CalQuity AI Engineer assessment.

The system answers natural-language questions about orders, accounts, tickets, cancellation policies, and service credits — while correctly handling an intentionally imperfect source base: deprecated policy documents, customer-specific contracts that override general policy, and historical tickets that may contain incorrect resolutions.

Supports two user contexts in one app:

Customer-facing chat — scoped to the logged-in customer's own account, orders, and tickets.
Internal support/ops chat — cross-account visibility, plus a proactive issue-detection view.
FEATURES
Natural-language chatbot over the full ParcelPilot data pack (policies, SOPs, agreements, product docs, and structured account/order/ticket data)
Source-of-truth hierarchy: signed customer agreement -> current policy -> product docs -> historical tickets (context only, never authoritative)
Access control enforced at the tool/data layer, not just via prompt instructions — customers cannot retrieve another account's orders, tickets, or contract terms even if they ask
Three distinct tool types: document retrieval (RAG), structured data lookup/calculation, and state-changing actions
Confirmation-gated actions — escalations and ticket creation are proposed as drafts and only executed after explicit user confirmation
Proactive issue detection (internal only) — surfaces recurring/duplicate issues, multi-customer problems, and carrier-fault trends without being asked
Chat interface shows which tool was used for every response, including arguments and raw results
ARCHITECTURE

Streamlit UI (streamlitapp.py)

Mocked login (role + account)
Renders tool-use badges
Maintains multi-turn conversation state
|
v
LangGraph agent (app.py)
System prompt + tool-calling loop (agent <-> tools)
|
+---------------------------+
| |
Chroma vector store (PDFs) pandas over the Excel workbook
search_documents tool - accounts/orders/tickets tools

LLM: openai/gpt-oss-20b via Groq (swap in app.py if using another provider)
Embeddings: BAAI/bge-small-en-v1.5 (HuggingFace, local)
Vector store: Chroma, persisted locally to parcel_pilot_db/
Structured data: pandas over the assessment .xlsx — chosen over embedding the spreadsheet, since billing/cancellation questions need exact lookups and arithmetic (e.g. minutes past a pickup window), not semantic similarity
Orchestration: LangGraph StateGraph — a single agent node bound to all tools, looping through a ToolNode until the model returns a final answer

TOOLS

search_documents
Type: Document retrieval
Notes: Chroma similarity search over all 6 PDFs; filters out other customers' agreement content for customer sessions

get_account / get_order / get_ticket
Type: Structured lookup
Notes: Single-record lookup by ID, scoped to the logged-in account for customer sessions

list_orders / get_all_tickets
Type: Structured lookup
Notes: Multi-record listing; customer sessions see only their own records, internal staff see all

detect_proactive_issues
Type: Structured lookup / analysis
Notes: Internal-only. Surfaces recurring issues, multi-open-ticket accounts, and carrier faults

propose_escalation -> create_escalation
Type: State-changing (two-step)
Notes: Draft is prepared and shown to the user; nothing is created until explicit confirmation

propose_ticket -> create_ticket
Type: State-changing (two-step)
Notes: Same propose/confirm pattern for customer-raised tickets

ACCESS CONTROL

Enforced in the tool functions themselves, not the system prompt — every scoped tool checks the session's role/account before returning data:

if SESSION_ROLE == "customer" and record["account_id"] != SESSION_ACCOUNT_ID:
    return {"error": "Not authorized to view this order."}

The Streamlit sidebar mocks login as either a specific customer account or internal support/ops staff, so this can be verified live by switching identity and re-asking the same question.

SETUP

Prerequisites:

Python 3.10+
A Groq API key (or swap ChatGroq in app.py for your preferred provider)

Installation:

git clone <this-repo-url>
cd parcelpilot-support-assistant
python -m venv .venv
source .venv/bin/activate   (Windows: .venv\Scripts\activate)
pip install -r requirements.txt

Environment variables:

Create a .env file in the project root:

GROQ_API_KEY=your_key_here

Data pack:

Place the candidate data pack (the 6 PDFs + ParcelPilot_Assessment_Data.xlsx) in a local folder, and update the path in app.py:

loader = PyPDFDirectoryLoader(r"path/to/AI Agent Assessment - Candidate Pack")
...
excel_path = r"path/to/AI Agent Assessment - Candidate Pack/ParcelPilot_Assessment_Data.xlsx"

Run:

streamlit run streamlitapp.py

The vector store is built once and persisted to parcel_pilot_db/ on first run; subsequent runs load from disk. Delete that folder to force a rebuild (e.g. after changing document metadata/tagging).

USAGE
Use the sidebar to log in as either a specific customer account or Support/Ops staff.
Ask questions in plain English — e.g.:
"Can Northstar cancel ORD-1001 without a fee?"
"A pickup is 3 hours late due to carrier fault — do I get a service credit?"
"Escalate ticket TKT-505, it's a possible security issue."
(as Support/Ops) "What issues need attention right now?"
Each response shows a badge for the tool(s) used, with an expandable panel for the raw tool output.
Switching identity in the sidebar clears the conversation, so cross-account access can be tested cleanly without stale context leaking between sessions.
KNOWN LIMITATIONS / TRADE-OFFS
Session identity is global state, not per-request — fine for a single-user local demo, not safe for concurrent multi-user deployment. A production version would thread identity through per-session/request context instead.
Document access scoping for agreements currently matches on filename substrings ("Northstar" in source) rather than structured metadata tags. This works correctly for the supplied dataset (only Northstar and LumenWorks have signed agreements) but wouldn't generalize automatically if new customer-specific documents were added — a metadata-tagging approach (tagging each PDF with an account_id at ingestion time) would be the more robust fix.
Proactive issue detection uses simple heuristics (exact/substring matching for recurring tickets, fixed thresholds for backlog size) rather than semantic similarity or a fully policy-derived SLA model. Documented as a deliberate scope decision given time constraints — see the Product Note for what a fuller version would add (fuzzy/semantic duplicate matching, SLA-breach timing derived from policy + agreement targets).
Escalation confirmation is prompt-enforced, not a hard execution gate. LangGraph's interrupt/checkpointer mechanism would provide a stronger, non-bypassable confirmation gate for a production system.
