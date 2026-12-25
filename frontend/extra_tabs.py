import pandas as pd
import requests
import streamlit as st


def pick(projects, key):
    if not projects:
        st.info("No projects yet. Submit one in 'Project Input' first.")
        return None
    options = {f"#{p['project_id']} - {p['project_name']} ({p['project_type']})": p for p in projects}
    return options[st.selectbox("Select Project", list(options), key=key)]


def post(url, body):
    try:
        r = requests.post(url, json=body, timeout=120)
        if r.ok:
            return r.json()
        st.error(r.json().get("detail", r.text))
    except Exception as e:
        st.error(f"Request failed: {e}")


def agents(api, projects):
    st.header(":material/smart_toy: AI Agents Chatbot")
    p = pick(projects, "chat_project")
    if not p:
        return
    names = {"Research Agent (Live Web Search)": "research", "Math Agent": "math", "Code Agent": "code"}
    agent = names[st.selectbox("Select Agent", list(names))]
    history = st.session_state.setdefault(f"chat_{p['project_id']}_{agent}", [])
    if st.button(":material/delete: Clear"):
        history.clear()
    for m in history:
        st.chat_message(m["role"]).markdown(m["text"])
    with st.form("chat_form", clear_on_submit=True):
        text = st.text_area("Your message")
        sent = st.form_submit_button("Send Message", use_container_width=True)
    if sent and text.strip():
        out = post(f"{api}/api/projects/{p['project_id']}/chat",
                   {"agent": agent, "message": text, "history": history})
        if out:
            history += [{"role": "user", "text": text}, {"role": "assistant", "text": out["reply"]}]
            st.rerun()


def warning(api, projects):
    st.header(":material/notification_important: Early Warning & What-If Simulator")
    p = pick(projects, "warn_project")
    if not p:
        return
    saved = (p.get("risk_assessment") or {}).get("input_data")
    if not saved:
        st.info("Run a risk assessment for this project first.")
        return
    left, right = st.columns(2)
    now = post(f"{api}/api/predict", saved)
    if not now:
        return
    with left:
        st.subheader("Early Warning System")
        with st.container(border=True):
            st.metric("Failure risk score", f"{now['score']}%")
            st.markdown(f"**{now['level'].upper()}**")
        st.write(f"Random Forest model: **{now['ml_level']}** ({now['confidence']}% confidence)")
        st.caption("Model is trained on synthetic data; the score is not a measured probability.")
        st.bar_chart(pd.Series(now["probabilities"], name="Probability %"))
    with right:
        st.subheader("What-If Condition Simulator")
        with st.form(f"whatif_{p['project_id']}"):
            new = dict(saved)
            for k, v in saved.items():
                new[k] = st.slider(k.replace("_", " ").title(), 1, 5, int(v), key=f"{p['project_id']}_{k}")
            go = st.form_submit_button("Simulate What-If Impact", use_container_width=True)
        if go:
            sim = post(f"{api}/api/predict", new)
            if sim:
                st.metric("Simulated risk score", f"{sim['score']}%",
                          f"{sim['score'] - now['score']:+.2f}", delta_color="inverse")
                st.write(f"New level: **{sim['level']}**")


def dashboard(api, projects):
    st.header(":material/dashboard: Executive Risk Analytics Dashboard")
    p = pick(projects, "dash_project")
    if not p:
        return
    risk = p.get("risk_assessment")
    if not risk:
        st.info("Run a risk assessment for this project first.")
        return
    market = p.get("market_analysis") or {}
    swot = p.get("swot_analysis") or {}
    feas = p.get("feasibility_assessment") or {}
    plan = p.get("risk_mitigation") or {}
    a, b, c = st.columns(3)
    with a:
        st.subheader("Risk Analytics")
        st.metric("Overall Risk", f"{risk['overall_risk_score']}%", risk["risk_level"], delta_color="off")
        st.metric("Success Indicator", f"{risk['success_probability_indicator']}%")
        st.metric("Feasibility", f"{feas.get('feasibility_score', 'N/A')}")
        keys = ["financial", "market", "technical", "operational", "competition_regulatory"]
        st.bar_chart(pd.Series({k: risk[f"{k}_risk"] for k in keys}, name="Risk %"))
    findings = [f"Competitors found: {len(p.get('competitors', []))}",
                f"Market growth: {market.get('growth_rate', 'N/A')}"]
    findings += [str(x) for x in (swot.get("weaknesses") or [])[:3]]
    recs = [f"{r.get('title', 'Recommendation')}: {r.get('description', '')}" if isinstance(r, dict) else str(r)
            for r in (plan.get("recommendations") or [])[:4]]
    with b:
        st.subheader("Assessment Report")
        with st.container(border=True):
            st.markdown("**Key Findings**\n" + "".join(f"\n- {x}" for x in findings))
    with c:
        st.subheader("Strategic Insights")
        for r in recs or ["Generate recommendations to see insights."]:
            with st.container(border=True):
                st.write(r)
    report = "\n".join([f"# {p['project_name']}", f"Risk: {risk['overall_risk_score']}% ({risk['risk_level']})",
                        "", "## Key Findings", *[f"- {x}" for x in findings],
                        "", "## Insights", *[f"- {x}" for x in recs]])
    st.download_button("Export Report", report, file_name="risk_report.md")


def past(projects):
    st.header(":material/folder_open: Past Projects")
    if not projects:
        st.info("No projects yet.")
        return
    st.dataframe(pd.DataFrame([{
        "ID": p["project_id"], "Name": p["project_name"], "Industry": p["industry"],
        "Budget (USD)": p["budget"],
        "Risk %": (p.get("risk_assessment") or {}).get("overall_risk_score"),
        "Created": p["created_at"][:10]} for p in projects]), hide_index=True, use_container_width=True)
