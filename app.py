import os
import re
import json
from typing import Any, Dict, List, Optional

from dotenv import load_dotenv
from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse, JSONResponse
from pydantic import BaseModel

from azure.identity import DefaultAzureCredential
from azure.kusto.data import KustoClient, KustoConnectionStringBuilder
from azure.kusto.data.helpers import dataframe_from_result_table

from openai import AzureOpenAI

# ---------- ENV ----------
load_dotenv()

KUSTO_CLUSTER = os.getenv("KUSTO_CLUSTER")  # e.g. https://demo-cluster1.northcentralus.kusto.windows.net
KUSTO_DB = os.getenv("KUSTO_DB", "logdb")

AZURE_OPENAI_ENDPOINT = os.getenv("AZURE_OPENAI_ENDPOINT")
AZURE_OPENAI_API_KEY = os.getenv("AZURE_OPENAI_API_KEY")
AZURE_OPENAI_DEPLOYMENT = os.getenv("AZURE_OPENAI_DEPLOYMENT")  # deployment name in Foundry/AOAI
AZURE_OPENAI_API_VERSION = os.getenv("AZURE_OPENAI_API_VERSION", "2024-10-21")

ROW_LIMIT = int(os.getenv("ROW_LIMIT", "200"))  # keep payload small

if not all([KUSTO_CLUSTER, KUSTO_DB, AZURE_OPENAI_ENDPOINT, AZURE_OPENAI_API_KEY, AZURE_OPENAI_DEPLOYMENT]):
    # Don't crash import; UI will show a helpful error on /health
    pass

# ---------- CLIENTS ----------
aoai = AzureOpenAI(
    azure_endpoint=AZURE_OPENAI_ENDPOINT,
    api_key=AZURE_OPENAI_API_KEY,
    api_version=AZURE_OPENAI_API_VERSION,
)

# Use AAD auth for ADX (az login / VS Code / interactive browser)
credential = DefaultAzureCredential(
    exclude_environment_credential=True,
    exclude_managed_identity_credential=True,
    exclude_shared_token_cache_credential=True,
    exclude_visual_studio_code_credential=True,
    exclude_powershell_credential=True,
    exclude_interactive_browser_credential=False,
)

kcsb = KustoConnectionStringBuilder.with_azure_token_credential(KUSTO_CLUSTER, credential)
kusto = KustoClient(kcsb)

# ---------- APP ----------
app = FastAPI(title="Internal Log Copilot")


class AskRequest(BaseModel):
    question: str
    time_range_hours: int = 24
    service: Optional[str] = None
    max_rows: int = 200


class AskResponse(BaseModel):
    kql: str
    rows: List[Dict[str, Any]]
    analysis: str


KQL_SYSTEM = """You generate Kusto Query Language (KQL) for Azure Data Explorer.
Rules:
- Output ONLY valid KQL (no backticks, no explanations).
- Query table: Telemetry (in database logdb).
- Columns include: TimeGenerated, Level, Service, Host, Operation, DurationMs, StatusCode, TraceId, SpanId, Message, LogType, Environment, Region, TenantId, UserId.
- Always filter by TimeGenerated using a relative window (e.g. ago(1h), ago(24h)).
- Always project only needed columns.
- Always cap output size using `take` or aggregation.
- If user asks for counts/trends, use summarize/bin.
- If user asks for errors/failures, filter Level in ("Error","Critical") and/or StatusCode >= 400.
- Prefer queries that are safe and cheap.
"""

ANALYSIS_SYSTEM = """You are an SRE log analyst.
Given:
- the user's question
- the KQL that was executed
- the query results (JSON rows)
Respond in Markdown with:
1) Direct answer (1-2 lines)
2) Evidence (numbers + what it implies)
3) Likely causes (ranked, short)
4) Next steps (actionable KQL follow-ups)
Do not invent facts not present in rows.
"""


def call_gpt(system: str, user: str) -> str:
    resp = aoai.chat.completions.create(
        model=AZURE_OPENAI_DEPLOYMENT,
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ],
        temperature=0.2,
    )
    return (resp.choices[0].message.content or "").strip()


def normalize_kql(kql: str) -> str:
    # fix common typo
    kql = re.sub(r"\bTelemtry\b", "Telemetry", kql, flags=re.IGNORECASE)
    return kql.strip()


def guard_kql(kql: str) -> None:
    lowered = kql.lower()

    # block control commands / writes
    if any(bad in lowered for bad in ["drop ", ".drop", ".delete", ".purge", ".set", ".alter", ".create"]):
        raise HTTPException(status_code=400, detail="Unsafe KQL detected. Only read queries are allowed.")

    # enforce table starts with Telemetry (allow leading whitespace/comments)
    if not re.search(r"^\s*Telemetry\b", kql, re.IGNORECASE):
        first = re.split(r"\s|\|", kql.strip(), maxsplit=1)[0]
        raise HTTPException(status_code=400, detail=f"LLM used wrong table '{first}'. Expected Telemetry.")

    # ensure time filter exists somewhere
    if "timegenerated" not in lowered:
        raise HTTPException(status_code=400, detail="KQL missing TimeGenerated filter.")


def run_kql(kql: str) -> List[Dict[str, Any]]:
    try:
        response = kusto.execute(KUSTO_DB, kql)
        primary = response.primary_results[0]
        df = dataframe_from_result_table(primary).head(ROW_LIMIT)
        return json.loads(df.to_json(orient="records", date_format="iso"))
    except Exception as e:
        raise HTTPException(status_code=400, detail=f"KQL execution failed: {e}")


@app.get("/health")
def health():
    missing = []
    for key in ["KUSTO_CLUSTER", "KUSTO_DB", "AZURE_OPENAI_ENDPOINT", "AZURE_OPENAI_API_KEY", "AZURE_OPENAI_DEPLOYMENT"]:
        if not os.getenv(key):
            missing.append(key)
    return {"ok": len(missing) == 0, "missing": missing}


@app.post("/ask", response_model=AskResponse)
def ask(req: AskRequest):
    max_rows = min(max(req.max_rows, 1), 500)

    constraints = [
        f"Time window: last {req.time_range_hours} hours",
        f"Row limit: {max_rows}",
    ]
    if req.service:
        constraints.append(f"Service filter: {req.service}")

    kql_user = f"""User question: {req.question}
Constraints: {", ".join(constraints)}

Generate KQL now."""
    kql = normalize_kql(call_gpt(KQL_SYSTEM, kql_user))
    guard_kql(kql)

    rows = run_kql(kql)

    analysis_user = f"""Question: {req.question}

KQL:
{kql}

Rows (up to {min(len(rows), max_rows)}):
{json.dumps(rows[:max_rows], ensure_ascii=False)[:120000]}
"""
    analysis = call_gpt(ANALYSIS_SYSTEM, analysis_user)

    return AskResponse(kql=kql, rows=rows[:max_rows], analysis=analysis)


# ---------- CHATGPT-STYLE UI ----------
@app.get("/", response_class=HTMLResponse)
def chat_ui():
    return """
<!doctype html>
<html>
<head>
  <meta charset="utf-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1" />
  <title>Internal Log Copilot</title>
  <style>
    :root{
      --bg:#0b0f14;
      --panel:#0f172a;
      --panel2:#0b1220;
      --text:#e6edf3;
      --muted:#9fb0c3;
      --border:#223044;
      --bubble-user:#1d4ed8;
      --bubble-bot:#111a2a;
      --accent:#22c55e;
      --shadow: 0 10px 30px rgba(0,0,0,.35);
      --radius: 16px;
      --mono: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, "Liberation Mono", "Courier New", monospace;
      --sans: ui-sans-serif, system-ui, -apple-system, Segoe UI, Roboto, Arial, "Apple Color Emoji","Segoe UI Emoji";
    }
    *{box-sizing:border-box}
    html,body{height:100%}
    body{
      margin:0;
      font-family:var(--sans);
      background: radial-gradient(1200px 800px at 30% 10%, rgba(29,78,216,.18), transparent 60%),
                  radial-gradient(900px 700px at 70% 0%, rgba(34,197,94,.12), transparent 60%),
                  var(--bg);
      color:var(--text);
    }
    .app{display:flex; height:100vh; width:100vw;}
    /* Sidebar */
    .sidebar{
      width:280px;
      border-right:1px solid rgba(255,255,255,.06);
      background: rgba(10,14,20,.85);
      backdrop-filter: blur(10px);
      padding:14px;
      display:flex;
      flex-direction:column;
      gap:12px;
    }
    .brand{
      display:flex; align-items:center; gap:10px;
      padding:10px 10px;
      border-radius:12px;
    }
    .logo{
      width:34px; height:34px; border-radius:10px;
      background: linear-gradient(135deg, rgba(34,197,94,.9), rgba(29,78,216,.9));
      box-shadow: var(--shadow);
    }
    .brand h1{font-size:14px; margin:0}
    .brand p{font-size:12px; margin:0; color:var(--muted)}
    .newchat{
      display:flex; gap:10px; align-items:center;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(17,24,39,.6);
      padding:10px 12px;
      border-radius:12px;
      cursor:pointer;
      user-select:none;
    }
    .newchat:hover{border-color: rgba(255,255,255,.18)}
    .newchat .plus{
      width:22px; height:22px; border-radius:8px;
      display:grid; place-items:center;
      background: rgba(34,197,94,.15);
      border:1px solid rgba(34,197,94,.35);
      color: var(--accent);
      font-weight:800;
    }
    .sidebar .sectionTitle{font-size:12px; color:var(--muted); margin-top:6px}
    .history{
      display:flex; flex-direction:column; gap:8px;
      overflow:auto;
      padding-right:4px;
    }
    .chatItem{
      padding:10px 12px;
      border-radius:12px;
      border:1px solid rgba(255,255,255,.08);
      background: rgba(15,23,42,.35);
      color: var(--muted);
      font-size:13px;
    }
    .footerNote{
      margin-top:auto;
      font-size:12px;
      color:var(--muted);
      border-top:1px solid rgba(255,255,255,.06);
      padding-top:12px;
      line-height:1.4;
    }

    /* Main */
    .main{flex:1; display:flex; flex-direction:column; min-width:0;}
    .topbar{
      height:56px;
      display:flex;
      align-items:center;
      justify-content:space-between;
      padding:10px 16px;
      border-bottom:1px solid rgba(255,255,255,.06);
      background: rgba(10,14,20,.55);
      backdrop-filter: blur(10px);
    }
    .controls{display:flex; gap:10px; align-items:center; flex-wrap:wrap;}
    .pill{
      display:flex; align-items:center; gap:8px;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(17,24,39,.55);
      padding:8px 10px;
      border-radius:999px;
      color:var(--muted);
      font-size:13px;
    }
    select,input{
      background: rgba(11,18,32,.9);
      color: var(--text);
      border:1px solid rgba(255,255,255,.10);
      border-radius:10px;
      padding:6px 10px;
      outline:none;
      font-size:13px;
    }
    input{width:160px}
    .btn{
      border:none;
      background: rgba(34,197,94,.9);
      color:#06210f;
      padding:10px 12px;
      border-radius:12px;
      font-weight:800;
      cursor:pointer;
    }
    .btn:disabled{opacity:.6; cursor:not-allowed}
    .btn.secondary{
      background: rgba(255,255,255,.06);
      color: var(--text);
      border:1px solid rgba(255,255,255,.12);
      font-weight:700;
    }

    /* Chat column */
    .chatWrap{
      flex:1;
      overflow:auto;
      padding: 18px 0;
    }
    .chatCol{
      width:min(860px, 92vw);
      margin: 0 auto;
      padding: 0 14px;
      display:flex;
      flex-direction:column;
      gap:14px;
    }
    .msgRow{display:flex; gap:10px; align-items:flex-start;}
    .avatar{
      width:28px; height:28px; border-radius:10px;
      background: rgba(255,255,255,.08);
      border:1px solid rgba(255,255,255,.10);
      display:grid; place-items:center;
      color: var(--muted);
      flex:0 0 auto;
      margin-top:2px;
      font-weight:800;
      font-size:12px;
    }
    .bubble{
      max-width: 100%;
      background: rgba(17,26,42,.55);
      border:1px solid rgba(255,255,255,.08);
      border-radius: var(--radius);
      padding:12px 14px;
      box-shadow: 0 10px 25px rgba(0,0,0,.22);
      line-height:1.45;
      overflow:hidden;
    }
    .userRow{justify-content:flex-end;}
    .userRow .bubble{
      background: linear-gradient(180deg, rgba(29,78,216,.95), rgba(29,78,216,.75));
      border: 1px solid rgba(255,255,255,.10);
    }
    .userRow .avatar{display:none;}
    .metaRow{
      margin-left: 38px;
      margin-top: -6px;
      font-size:12px;
      color: var(--muted);
    }
    .bubble h1,.bubble h2,.bubble h3{margin: 10px 0 6px}
    .bubble p{margin: 8px 0}
    .bubble ul{margin: 8px 0 8px 18px}
    .bubble code{font-family: var(--mono)}
    .bubble pre{
      background: rgba(11,18,32,.9);
      border:1px solid rgba(255,255,255,.08);
      border-radius:12px;
      padding:10px;
      overflow:auto;
      font-family: var(--mono);
      font-size: 12.5px;
      line-height: 1.45;
    }
    details{
      margin-top: 10px;
      border:1px solid rgba(255,255,255,.08);
      border-radius:12px;
      background: rgba(11,18,32,.45);
      overflow:hidden;
    }
    summary{
      cursor:pointer;
      padding:10px 12px;
      color: var(--muted);
      list-style:none;
      display:flex;
      justify-content:space-between;
      align-items:center;
      font-size:13px;
    }
    summary::-webkit-details-marker{display:none}
    details .inner{padding: 0 12px 12px}

    /* Composer */
    .composerWrap{
      border-top:1px solid rgba(255,255,255,.06);
      background: rgba(10,14,20,.55);
      backdrop-filter: blur(10px);
      padding: 14px 0 18px;
    }
    .composer{
      width:min(860px, 92vw);
      margin: 0 auto;
      padding: 0 14px;
    }
    .inputBox{
      display:flex;
      gap:10px;
      align-items:flex-end;
      border:1px solid rgba(255,255,255,.10);
      background: rgba(17,24,39,.55);
      border-radius: 16px;
      padding: 10px;
    }
    textarea{
      width:100%;
      border:none;
      outline:none;
      resize:none;
      background: transparent;
      color: var(--text);
      font-size:14px;
      line-height:1.35;
      padding: 6px 8px;
      max-height: 180px;
    }
    .sendBtn{
      border:none;
      background: rgba(34,197,94,.92);
      color:#06210f;
      padding:10px 14px;
      border-radius: 14px;
      font-weight:900;
      cursor:pointer;
      flex:0 0 auto;
    }
    .sendBtn:disabled{opacity:.6; cursor:not-allowed}
    .hint{
      margin-top:10px;
      color: var(--muted);
      font-size:12px;
      display:flex;
      justify-content:space-between;
      gap:12px;
      flex-wrap:wrap;
    }
    a{color:inherit}
  </style>
</head>
<body>
  <div class="app">
    <aside class="sidebar">
      <div class="brand">
        <div class="logo"></div>
        <div>
          <h1>Internal Log Copilot</h1>
          <p>NL → KQL → ADX → Analysis</p>
        </div>
      </div>

      <div class="newchat" onclick="newChat()">
        <div class="plus">+</div>
        <div style="font-weight:700; font-size:13px;">New chat</div>
      </div>

      <div class="sectionTitle">Chats</div>
      <div class="history" id="history">
        <div class="chatItem">Today — demo session</div>
        <div class="chatItem">Yesterday — errors & latency</div>
        <div class="chatItem">Pinned — “how to investigate 5xx”</div>
      </div>

      <div class="footerNote">
        <div><b>Tip:</b> Keep questions specific.</div>
        <div style="margin-top:6px;">Examples:</div>
        <div>• “Top 5 errors in the last hour”</div>
        <div>• “Which service has the most 5xx in 6h?”</div>
        <div>• “Latency spikes for devops today?”</div>
      </div>
    </aside>

    <main class="main">
      <div class="topbar">
        <div style="font-weight:800;">Chat</div>
        <div class="controls">
          <div class="pill">
            Time:
            <select id="hours">
              <option value="1">1h</option>
              <option value="6">6h</option>
              <option value="12">12h</option>
              <option value="24" selected>24h</option>
              <option value="72">72h</option>
              <option value="168">7d</option>
            </select>
          </div>

          <div class="pill">
            Service:
            <input id="service" placeholder="optional (e.g., auth)" />
          </div>

          <div class="pill">
            Rows:
            <select id="maxRows">
              <option value="50">50</option>
              <option value="100">100</option>
              <option value="200" selected>200</option>
              <option value="500">500</option>
            </select>
          </div>

          <button class="btn secondary" onclick="clearChat()">Clear</button>
        </div>
      </div>

      <div class="chatWrap" id="chatWrap">
        <div class="chatCol" id="chat">
          <!-- messages -->
        </div>
      </div>

      <div class="composerWrap">
        <div class="composer">
          <div class="inputBox">
            <textarea id="q" rows="1" placeholder="Message Internal Log Copilot..."></textarea>
            <button id="sendBtn" class="sendBtn" onclick="send()">Send</button>
          </div>
          <div class="hint">
            <div>Enter to send • Shift+Enter for newline</div>
            <div><span id="status" style="color: var(--muted);"></span></div>
          </div>
        </div>
      </div>
    </main>
  </div>

<script>
  const chat = document.getElementById('chat');
  const q = document.getElementById('q');
  const btn = document.getElementById('sendBtn');
  const statusEl = document.getElementById('status');
  const chatWrap = document.getElementById('chatWrap');

  function newChat(){
    clearChat();
    addBot("New chat started. Ask me about Telemetry logs.");
  }

  function clearChat(){
    chat.innerHTML = "";
    q.value = "";
    q.style.height = "auto";
    q.focus();
  }

  function scrollToBottom(){
    chatWrap.scrollTop = chatWrap.scrollHeight;
  }

  function addUser(text){
    const row = document.createElement('div');
    row.className = 'msgRow userRow';
    row.innerHTML = `<div class="bubble">${escapeHtml(text).replaceAll("\\n","<br/>")}</div>`;
    chat.appendChild(row);
    scrollToBottom();
  }

  function addBotMarkdown(md, kql="", rows=null){
    // very light markdown rendering: headings, bullets, code fences
    const html = renderMarkdown(md);

    const row = document.createElement('div');
    row.className = 'msgRow';
    row.innerHTML = `
      <div class="avatar">AI</div>
      <div class="bubble">${html}</div>
    `;
    chat.appendChild(row);

    if (kql || (rows && rows.length)){
      const meta = document.createElement('div');
      meta.className = 'metaRow';

      let extra = '';
      if (kql){
        extra += `
          <details>
            <summary><span>Generated KQL</span><span>⌄</span></summary>
            <div class="inner"><pre>${escapeHtml(kql)}</pre></div>
          </details>
        `;
      }
      if (rows && rows.length){
        extra += `
          <details>
            <summary><span>Rows (preview)</span><span>⌄</span></summary>
            <div class="inner"><pre>${escapeHtml(JSON.stringify(rows.slice(0,50), null, 2))}</pre></div>
          </details>
        `;
      }
      meta.innerHTML = extra;
      chat.appendChild(meta);
    }

    scrollToBottom();
  }

  function addBot(text){
    addBotMarkdown(text);
  }

  function escapeHtml(s){
    return String(s)
      .replaceAll('&','&amp;')
      .replaceAll('<','&lt;')
      .replaceAll('>','&gt;')
      .replaceAll('"','&quot;')
      .replaceAll("'","&#039;");
  }

  function renderMarkdown(md){
    // code fences ```...```
    md = md.replace(/```([\\s\\S]*?)```/g, (m, code) => {
      return `<pre>${escapeHtml(code.trim())}</pre>`;
    });

    // headings
    md = md.replace(/^### (.*)$/gm, "<h3>$1</h3>");
    md = md.replace(/^## (.*)$/gm, "<h2>$1</h2>");
    md = md.replace(/^# (.*)$/gm, "<h1>$1</h1>");

    // bold
    md = md.replace(/\\*\\*(.*?)\\*\\*/g, "<b>$1</b>");

    // bullets
    md = md.replace(/^\\- (.*)$/gm, "<li>$1</li>");
    md = md.replace(/(<li>[\\s\\S]*?<\\/li>)/g, "<ul>$1</ul>");

    // paragraphs / line breaks
    md = md
      .split("\\n\\n")
      .map(block => {
        if (block.trim().startsWith("<h") || block.trim().startsWith("<ul>") || block.trim().startsWith("<pre>")) return block;
        return `<p>${block.replaceAll("\\n","<br/>")}</p>`;
      })
      .join("");

    return md;
  }

  async function send(){
    const question = q.value.trim();
    if (!question) return;

    const hours = parseInt(document.getElementById('hours').value, 10);
    const serviceVal = document.getElementById('service').value.trim();
    const maxRows = parseInt(document.getElementById('maxRows').value, 10);

    addUser(question);
    q.value = "";
    q.style.height = "auto";

    btn.disabled = true;
    statusEl.textContent = "Running KQL…";

    try{
      const body = {
        question,
        time_range_hours: hours,
        service: serviceVal ? serviceVal : null,
        max_rows: maxRows
      };

      const res = await fetch('/ask', {
        method:'POST',
        headers:{'Content-Type':'application/json'},
        body: JSON.stringify(body)
      });

      const text = await res.text();
      if (!res.ok){
        statusEl.textContent = "";
        addBotMarkdown("**Error**\\n\\n" + text);
        return;
      }

      const data = JSON.parse(text);
      statusEl.textContent = "Done";

      addBotMarkdown(data.analysis || "(no analysis)", data.kql || "", data.rows || []);

    } catch(e){
      statusEl.textContent = "";
      addBotMarkdown("**Exception**\\n\\n" + (e?.message || e));
    } finally {
      btn.disabled = false;
      setTimeout(() => statusEl.textContent = "", 900);
      q.focus();
    }
  }

  // autosize textarea
  q.addEventListener('input', () => {
    q.style.height = "auto";
    q.style.height = Math.min(q.scrollHeight, 180) + "px";
  });

  q.addEventListener('keydown', (ev) => {
    if (ev.key === 'Enter' && !ev.shiftKey){
      ev.preventDefault();
      send();
    }
  });

  // boot message
  addBot("Ask me about your **Telemetry** logs. I’ll generate KQL, query ADX, and explain results.");
</script>
</body>
</html>
"""


if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="127.0.0.1", port=8000, reload=True)
