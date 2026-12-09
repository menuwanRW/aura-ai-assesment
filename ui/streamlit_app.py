"""Streamlit UI: chat (multi-turn, streaming) + live Agent Activity panel (nodes, tools, retrieval, memory, validation)."""
import json
import os
import uuid

import httpx
import streamlit as st

API = os.getenv("API_URL", "http://localhost:8000")
st.set_page_config(page_title="Aura - Aurora Bank Knowledge Assistant", layout="wide")

ICON = {"node_start": "▶️", "node_end": "✅", "node_error": "❌", "retrieval": "🔎", "tool_call": "🛠️", "tool_result": "📦",
        "memory": "🧠", "validation": "🛡️", "rlm": "🌀", "supervisor": "🧭", "approval_required": "✋", "approval": "✋",
        "generation": "✍️", "final": "🏁", "error": "🚨", "draft_reset": "🔁", "state_update": "📍"}


def describe(ev: dict) -> str:
    t = ev["type"]
    if t in ("node_start", "node_end", "node_error"):
        extra = f" ({ev['ms']} ms)" if "ms" in ev else (f" - {ev['error']}" if "error" in ev else "")
        return f"**{ev['node']}** {t.split('_')[1]}{extra}"
    if t == "supervisor":
        return f"intent=`{ev['intent']}` plan={ev['plan']} filters={ev['filters']} - {ev['reasoning']} {ev['notes'] or ''}"
    if t == "retrieval":
        if ev.get("status") == "complete":
            docs = ", ".join(f"{h['doc_id']}({h['score']})" for h in ev["hits"][:6])
            return f"retrieval complete via `{ev['backend']}`{' (DEGRADED)' if ev['degraded'] else ''}: {docs or 'no hits'}"
        return f"retrieval {ev.get('status')}: {ev.get('query', ev.get('note', ''))}"
    if t == "rlm":
        return f"RLM[{ev.get('depth', 0)}] {ev['stage']} " + (ev.get("message") or ev.get("reason") or ev.get("question") or "")
    if t == "tool_call":
        return f"tool `{ev['tool']}` {ev['status']} args={json.dumps(ev['args'])[:150]}"
    if t == "tool_result":
        return f"tool `{ev['tool']}` {'ok' if ev['ok'] else 'FAILED: ' + str(ev.get('error'))} {ev.get('preview', '')[:120]}"
    if t == "memory":
        return ev["message"]
    if t == "validation":
        return f"{ev['stage']} validation: {ev.get('status', 'passed' if ev.get('passed') else 'blocked')} {ev.get('checks') or ev.get('findings') or ''} {ev.get('issues') or ''}"
    if t == "approval_required":
        return f"approval needed for `{ev['tool']}` ({ev['risk']})"
    if t == "approval":
        return f"approval decision: {'APPROVED' if ev['approved'] else 'REJECTED'} by {ev.get('approver')}"
    if t == "generation":
        return f"final response generation (attempt {ev['attempt']})"
    if t == "final":
        return f"final answer ready, {len(ev['citations'])} citation(s), degraded={ev['degraded']}"
    return t


def render_panel(ph, events):
    active = next((e["node"] for e in reversed(events) if e["type"] == "node_start"
                   and not any(x["type"] == "node_end" and x["node"] == e["node"] for x in events[events.index(e):])), "idle")
    with ph.container():
        st.markdown(f"**Active node:** `{active}`")
        plans = [e for e in events if e["type"] == "rlm" and e["stage"] == "plan"]
        if plans:
            with st.expander(f"RLM generated plan(s): {len(plans)}"):
                for p in plans:
                    st.code(p["code"], language="python")
        st.markdown("\n".join(f"- {ICON.get(e['type'], '•')} {describe(e)}" for e in events
                              if e["type"] not in ("token", "state_update", "turn_started"))[-6000:])


def stream_events(path, payload):
    headers = {"Authorization": f"Bearer {st.session_state.token}"}
    try:
        with httpx.stream("POST", API + path, json=payload, headers=headers, timeout=None) as r:
            if r.status_code == 429:
                yield {"type": "error", "message": f"Rate limit hit - retry in {r.headers.get('Retry-After', '?')}s"}
                return
            if r.status_code >= 400:
                r.read()
                yield {"type": "error", "message": f"API error {r.status_code}: {r.text[:200]}"}
                return
            for line in r.iter_lines():
                if line.startswith("data: "):
                    yield json.loads(line[6:])
    except httpx.HTTPError as exc:
        yield {"type": "error", "message": f"Cannot reach API: {exc}"}


ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("session_id", uuid.uuid4().hex[:12])
ss.setdefault("events", [])
ss.setdefault("pending", None)
ss.setdefault("token", None)

with st.sidebar:
    st.title("Aura")
    st.caption("Aurora Commercial Bank - internal knowledge assistant")
    if not ss.token:
        u = st.selectbox("User", ["viewer", "analyst", "admin"])
        p = st.text_input("Password", type="password", help="demo: <user>123")
        if st.button("Sign in"):
            r = httpx.post(f"{API}/auth/login", json={"username": u, "password": p})
            if r.status_code == 200:
                ss.token, ss.user = r.json()["access_token"], r.json()["user"]
                ss.info = httpx.get(f"{API}/me", headers={"Authorization": f"Bearer {ss.token}"}).json()
                st.rerun()
            else:
                st.error("Invalid credentials")
        st.stop()
    st.success(f"{ss.user['display_name']} ({ss.user['role']})")
    st.caption(f"Clearance: {', '.join(ss.info['access_levels'])}")
    st.caption(f"Tools: {', '.join(ss.info['tools'])}")
    if st.button("New conversation"):
        ss.messages, ss.events, ss.session_id, ss.pending = [], [], uuid.uuid4().hex[:12], None
        st.rerun()
    if st.button("Sign out"):
        ss.clear()
        st.rerun()

chat_col, act_col = st.columns([3, 2])
with act_col:
    st.subheader("Agent activity")
    panel = st.empty()
    render_panel(panel, ss.events)

with chat_col:
    st.subheader("Chat")
    for i, m in enumerate(ss.messages):
        with st.chat_message(m["role"]):
            st.markdown(m["content"])
            if m.get("citations"):
                with st.expander(f"Sources ({len(m['citations'])})"):
                    for c in m["citations"]:
                        st.markdown(f"**[{c['doc_id']}]** {c['title']} - {c['department']}/{c['document_type']} ({c['access_level']}, {c['date']})  \n> {c['snippet']}")
            if m.get("turn_id") and m["role"] == "assistant":
                c1, c2, _ = st.columns([1, 1, 8])
                for col, rating, icon in ((c1, 1, "👍"), (c2, -1, "👎")):
                    if col.button(icon, key=f"fb{rating}{i}"):
                        httpx.post(f"{API}/feedback", json={"turn_id": m["turn_id"], "rating": rating},
                                   headers={"Authorization": f"Bearer {ss.token}"})
                        st.toast("Thanks for the feedback")


def run(path, payload):
    ss.events, draft, ss.pending = [], "", None
    with chat_col:
        with st.chat_message("assistant"):
            out = st.empty()
            for ev in stream_events(path, payload):
                ss.events.append(ev)
                if ev["type"] == "token":
                    draft += ev["text"]
                    out.markdown(draft + "▌")
                elif ev["type"] == "draft_reset":
                    draft = ""
                elif ev["type"] == "final":
                    out.markdown(ev["answer"])
                    ss.messages.append({"role": "assistant", "content": ev["answer"], "citations": ev["citations"], "turn_id": ev["turn_id"]})
                elif ev["type"] == "approval_required":
                    ss.pending = ev
                    out.warning(f"Human approval required to run `{ev['tool']}`.")
                elif ev["type"] == "error":
                    out.error(ev["message"])
                render_panel(panel, ss.events)
    st.rerun() if ss.pending or ss.messages else None


if ss.get("resume") is not None:
    approved, ss.resume = ss.resume, None
    run("/chat/approve", {"turn_id": ss.pending_turn, "approved": approved})

if ss.pending:
    with chat_col:
        p = ss.pending
        st.warning(f"✋ **Approval required** - `{p['tool']}` ({p['risk']})  \nArguments: `{json.dumps(p['args'])}`")
        a, b = st.columns(2)
        if a.button("Approve", type="primary"):
            ss.resume, ss.pending_turn = True, p["turn_id"]
            st.rerun()
        if b.button("Reject"):
            ss.resume, ss.pending_turn = False, p["turn_id"]
            st.rerun()

if prompt := st.chat_input("Ask about policies, runbooks, incidents, architecture..."):
    ss.messages.append({"role": "user", "content": prompt})
    with chat_col:
        with st.chat_message("user"):
            st.markdown(prompt)
    run("/chat/stream", {"message": prompt, "session_id": ss.session_id})
