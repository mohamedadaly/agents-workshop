# The Agent Is Just a For Loop

## A guided tour of `02_deep_agent_detail.py`

Most agent tutorials start with a framework and a single function call. That is a fine way to ship something, but it hides the interesting part: what actually happens between a user's question and a final answer.

[`02_deep_agent_detail.py`](../02_deep_agent_detail.py) is the opposite. It rebuilds the SQL agent from [`01_deep_agent.py`](../01_deep_agent.py) in plain Python — no `deepagents`, no LangGraph, no `SQLDatabaseToolkit`. What remains is a model, five tools, a dictionary for memory, and a `for` loop.

This post walks through that file from top to bottom: how tools become JSON schemas, how a conversation is remembered, how the ReAct loop works, and how the Streamlit app wires it all together.

> The deck that accompanies this post is [`slides/02-Deep Agent Details.html`](../slides/02-Deep%20Agent%20Details.html).

## Contents

- [Why rebuild it explicitly?](#why-rebuild-it-explicitly)
- [The file in one map](#the-file-in-one-map)
- [Run it](#run-it)
- [1. Tools: plain Python, no toolkit](#1-tools-plain-python-no-toolkit)
  - [`SQLTools`: four bound methods](#sqltools-four-bound-methods)
  - [The four SQL tools](#the-four-sql-tools)
  - [The search tool](#the-search-tool)
  - [Why `NoThrow` matters](#why-nothrow-matters)
- [2. From docstring to JSON schema](#2-from-docstring-to-json-schema)
  - [Step 1: split the docstring](#step-1-split-the-docstring)
  - [Step 2: parse the argument docs](#step-2-parse-the-argument-docs)
  - [Step 3: read the signature](#step-3-read-the-signature)
  - [Why not just call `bind_tools()`?](#why-not-just-call-bind_tools)
- [3. Memory: a dict with a `thread_id`](#3-memory-a-dict-with-a-thread_id)
  - [One `thread_id`, every turn](#one-thread_id-every-turn)
- [4. `DeepAgent`: the harness](#4-deepagent-the-harness)
  - [`__init__`](#__init__)
  - [How the model sees a turn](#how-the-model-sees-a-turn)
  - [The loop](#the-loop)
- [5. Wiring it into Streamlit](#5-wiring-it-into-streamlit)
  - [`build_agent()`](#build_agent)
  - [Connect and chat](#connect-and-chat)
  - [Rendering the trajectory](#rendering-the-trajectory)
- [6. Tracing: one turn, one trace](#6-tracing-one-turn-one-trace)
- [7. Failure modes worth knowing](#7-failure-modes-worth-knowing)
- [8. What to try next](#8-what-to-try-next)

---

## Why rebuild it explicitly?

The first agent uses `create_deep_agent(...)`, which gives you a lot for free:

- tool binding and schema generation
- a compiled LangGraph ReAct loop
- checkpointed memory keyed by `thread_id`
- planning and filesystem tools
- nested tracing

All of that is useful. It is also opaque when something goes wrong. The explicit version exists so you can point at the exact line where each ReAct step happens.

| Layer | `01_deep_agent.py` | `02_deep_agent_detail.py` |
| --- | --- | --- |
| Tools | `SQLDatabaseToolkit.get_tools()` | Hand-written `SQLTools` + `ddgs` |
| Schemas | `bind_tools()` / `BaseTool.args_schema` | `ModelTools` introspection |
| Binding | `model.bind_tools(tools)` | `tools=schemas` on every call |
| Loop | Compiled LangGraph graph | A plain Python `for` loop |
| Memory | LangGraph `InMemorySaver` | A dict + three methods |
| Planning | `write_todos` + filesystem tools injected | None — just the five tools |
| Tracing | Nested under the graph run | `@mlflow.trace` on `invoke()` |

Same shape, same pattern. The explicit version is slower to write and much easier to inspect.

---

## The file in one map

| Section | What it contains |
| --- | --- |
| `INSTRUCTIONS` | The SQL-agent system prompt |
| `SQLTools` | Four SQL tools as bound methods |
| `duckduckgo_search` | One module-level web-search tool |
| `InMemorySaver` | A `{thread_id: [messages]}` store |
| `ModelTools` | Docstring/signature → JSON tool schema |
| `DeepAgent` | The model + tool schemas + ReAct loop |
| `build_agent()` | Assembles the model, tools, and agent |
| Streamlit block | Sidebar, chat, trajectory rendering |

Everything is in one file on purpose. You can read it in one sitting.

---

## Run it

```bash
uv sync
uv run streamlit run 02_deep_agent_detail.py
```

Then open `http://localhost:8501`, confirm the database URI (`sqlite:///data/Chinook.db`), and click **Connect**.

To see the traces:

```bash
uv run mlflow ui --backend-store-uri sqlite:///data/mlflow.db
```

> **Model tag note:** the sidebar default in this file is `qwen3.5:4b-mlx`, which only runs on Apple Silicon. On Windows or Linux, pull `qwen3.5:4b` and select it instead.

---

## 1. Tools: plain Python, no toolkit

The original agent gets its tools from `SQLDatabaseToolkit`. The explicit version defines them directly.

### `SQLTools`: four bound methods

```python
class SQLTools:
    def __init__(self, db: SQLDatabase, llm: ChatOllama):
        self.db = db
        self.llm = llm  # the query checker needs a model too

    def sql_db_list_tables(self) -> str:
        return ", ".join(self.db.get_usable_table_names())

    def sql_db_schema(self, table_names: str) -> str:
        names = [name.strip() for name in table_names.split(",")]
        return self.db.get_table_info_no_throw(names)

    def sql_db_query_checker(self, query: str) -> str:
        ...

    def sql_db_query(self, query: str) -> str:
        return self.db.run_no_throw(query)

    def get_tools(self) -> list:
        return [
            self.sql_db_list_tables,
            self.sql_db_schema,
            self.sql_db_query_checker,
            self.sql_db_query,
        ]
```

Two design choices matter here.

**State lives on `self`.** `db` and `llm` are stored once, not captured separately by four closures. A bound method still exposes its name, signature, and docstring to introspection; `self` is already filled in when `self.sql_db_schema` is looked up, so it never appears as a tool parameter.

**The tools are deliberately boring.** `sql_db_list_tables` returns a comma-separated string. `sql_db_schema` delegates to `get_table_info_no_throw`. `sql_db_query` delegates to `run_no_throw`. The model sees simple text in and text out, which is exactly what a tool call needs.

### The four SQL tools

| Tool | Returns | Under the hood |
| --- | --- | --- |
| `sql_db_list_tables` | Table names | `db.get_usable_table_names()` |
| `sql_db_schema` | `CREATE TABLE` + sample rows | `db.get_table_info_no_throw()` |
| `sql_db_query_checker` | A checked/rewritten query | A second, tool-free `llm.invoke()` |
| `sql_db_query` | Rows or an error string | `db.run_no_throw()` |

`sql_db_query_checker` is the interesting one:

```python
def sql_db_query_checker(self, query: str) -> str:
    prompt = (
        f"{query}\n"
        f"Double check the {self.db.dialect} query above for common mistakes, including:\n"
        "- Using NOT IN with NULL values\n"
        "- Using UNION when UNION ALL should have been used\n"
        "- Using BETWEEN for exclusive ranges\n"
        # ...
        "Output the final SQL query only.\n\nSQL Query:"
    )
    return self.llm.invoke(prompt).content
```

It asks the model to review the query, but it calls `self.llm` directly, not a tool-bound model. That means the checker can rewrite a query but cannot decide to call another tool. No recursion, no accidental second agent inside the first one.

### The search tool

```python
def duckduckgo_search(query: str) -> str:
    with DDGS() as ddgs:
        results = list(ddgs.text(query, max_results=5))
    if not results:
        return "No good DuckDuckGo Search Result was found"
    return " ".join(result["body"] for result in results)
```

This is a module-level function because it needs neither `db` nor `llm`. It calls the `ddgs` package directly — the same library LangChain's `DuckDuckGoSearchRun` wraps — and returns one plain string of snippets.

### Why `NoThrow` matters

`run_no_throw()` and `get_table_info_no_throw()` return the database's error message as text instead of raising. That is intentional: the model can read the error, rewrite the query, and try again on the next loop iteration. The agent is allowed to fail in a way it can recover from.

The dispatch loop itself does not catch exceptions. If a tool raises for real, the turn fails. The `NoThrow` methods cover the expected failure mode — bad SQL — without swallowing everything.

---

## 2. From docstring to JSON schema

Ollama's chat API expects tools in an OpenAI-style shape:

```json
{
  "type": "function",
  "function": {
    "name": "sql_db_schema",
    "description": "Get the CREATE TABLE statement and a few sample rows...",
    "parameters": {
      "type": "object",
      "properties": {
        "table_names": {
          "type": "string",
          "description": "A comma-separated list of table names..."
        }
      },
      "required": ["table_names"]
    }
  }
}
```

`ModelTools` builds that shape from the function itself. It is the one piece of `bind_tools()` that genuinely needs reimplementing, because `model.bind(tools=schemas)` turned out to be little more than a wrapper that replays `tools=schemas` on every `.invoke()`.

### Step 1: split the docstring

```python
doc = inspect.getdoc(tool) or ""
description, _, args_doc = doc.partition("Args:")
description = " ".join(description.split())
```

Everything before `Args:` is the tool description — what the model reads to decide *when* to call the tool at all. Everything after is parsed into one description per argument.

### Step 2: parse the argument docs

```python
arg_descriptions: dict[str, str] = {}
last_arg = None

for line in args_doc.splitlines():
    line = line.strip()
    if not line:
        continue

    name, sep, rest = line.partition(":")
    if sep and name.isidentifier():
        arg_descriptions[name] = rest.strip()
        last_arg = name
    elif last_arg:
        arg_descriptions[last_arg] += " " + line
```

This handles Google-style `name: description` lines. If a description wraps onto a second line, the line does not start with `name:`, so it is folded into whichever argument was being built. That keeps long docs intact.

### Step 3: read the signature

```python
properties = {}
required = []

for name, param in inspect.signature(tool).parameters.items():
    if name == "self":
        continue
    properties[name] = {
        "type": "string",
        "description": arg_descriptions.get(name, ""),
    }
    if param.default is inspect.Parameter.empty:
        required.append(name)

parameters = {"type": "object", "properties": properties}
if required:
    parameters["required"] = required
```

Every parameter in this file is text — a SQL query, a table list, a search term — so every property is a string. A parameter without a default becomes required. `sql_db_list_tables()` takes no arguments, so its `properties` stays `{}` and `required` is omitted entirely; Ollama reads that as “call this with an empty args object.”

The final object is exactly what `convert_to_openai_tool` produces for the same function, which is what the real `bind_tools()` calls internally.

### Why not just call `bind_tools()`?

You could. But then the schema construction disappears into a library, and the loop would call a `RunnableBinding` instead of a plain model. The explicit version builds the schema list once, stores it on `self.tool_schemas`, and passes `tools=self.tool_schemas` on every call. That is all the binding wrapper was doing anyway.

---

## 3. Memory: a dict with a `thread_id`

The agent needs to remember earlier turns. LangGraph uses a checkpointer. The explicit version uses a dictionary.

```python
class InMemorySaver:
    def __init__(self):
        self._threads: dict[str, list] = {}

    def get_messages(self, thread_id: str) -> list:
        return self._threads.setdefault(thread_id, [])

    def append(self, thread_id: str, message) -> None:
        self.get_messages(thread_id).append(message)

    def seed_system_message(self, thread_id: str, system_prompt: str) -> None:
        if not self.get_messages(thread_id):
            self.append(thread_id, SystemMessage(content=system_prompt))
```

Three methods, three jobs:

- **`get_messages`** reads a thread and creates it lazily on first use.
- **`append`** is the only sanctioned write. Every `HumanMessage`, `AIMessage`, and `ToolMessage` goes through it.
- **`seed_system_message`** makes sure a new thread starts with the system prompt. It is a no-op once the thread has any history.

The store is exactly `{thread_id: [messages]}`. There is no persistence beyond the process; restart Streamlit and every thread is gone. That is the same lifetime as the real in-memory checkpointer, just without the checkpoint machinery around it.

### One `thread_id`, every turn

The Streamlit app creates a `thread_id` once per connection and reuses it:

```python
thread_id = st.session_state["thread_id"]
prior_len = len(agent.get_state(thread_id))
answer = agent.invoke(question, thread_id, max_steps)
full = agent.get_state(thread_id)
trajectory = [m for m in full[prior_len:] if m.type != "system"]
```

`prior_len` is the length before this turn, so `full[prior_len:]` is just the new messages. The `system` filter handles a subtlety: on a brand-new thread, `invoke()` seeds the system prompt before appending the question, which shifts the history by one. Without the filter, the trajectory would start with the system prompt instead of the user's question.

**Clear Chat** rotates the `thread_id` with a fresh `uuid4()`. The old thread is still in the dict, but nothing references it anymore.

Note that the app keeps two separate stores:

- `st.session_state["messages"]` — what the UI replays after a rerun.
- `InMemorySaver` — what the model sees as conversation history.

They mirror each other, but they are not the same object.

---

## 4. `DeepAgent`: the harness

`DeepAgent` is a small class that holds the model, the schemas, the dispatch map, the prompt, and the memory.

### `__init__`

```python
class DeepAgent:
    def __init__(self, model, tools, system_prompt, checkpointer):
        self.llm = model
        self.tool_schemas = ModelTools.schemas(tools)
        self.tools_by_name = {t.__name__: t for t in tools}
        self.tool_names = list(self.tools_by_name)
        self.system_prompt = system_prompt
        self.checkpointer = checkpointer
```

| Attribute | Job |
| --- | --- |
| `llm` | The `ChatOllama` instance |
| `tool_schemas` | The JSON list sent on every model call |
| `tools_by_name` | Name → callable dispatch map |
| `tool_names` | What the sidebar displays |
| `system_prompt` | Seeded as the first message |
| `checkpointer` | The `thread_id` → messages store |

The constructor takes the same four arguments as `create_deep_agent`, but there is no `RunnableBinding` and no graph compile step. `invoke()` reads these attributes directly.

### How the model sees a turn

```python
self.checkpointer.seed_system_message(thread_id, self.system_prompt)
self.checkpointer.append(thread_id, HumanMessage(content=question))
messages = self.checkpointer.get_messages(thread_id)
ai_message = self.llm.invoke(messages, tools=self.tool_schemas)
```

The system prompt is not a separate parameter to `invoke()`. It is message zero in the thread's own history, seeded once. On the second turn, the model receives the system prompt, the first question, the first answer, every tool call and result, and the new question — all in one list, plus the tool menu in one keyword argument.

### The loop

```python
@mlflow.trace(name="DeepAgent.invoke", span_type="AGENT")
def invoke(self, question: str, thread_id: str, max_steps: int) -> str | None:
    self.checkpointer.seed_system_message(thread_id, self.system_prompt)
    self.checkpointer.append(thread_id, HumanMessage(content=question))

    for _ in range(max_steps):
        messages = self.checkpointer.get_messages(thread_id)
        ai_message = self.llm.invoke(messages, tools=self.tool_schemas)
        self.checkpointer.append(thread_id, ai_message)

        if not ai_message.tool_calls:
            return ai_message.content

        for tool_call in ai_message.tool_calls:
            tool = self.tools_by_name[tool_call["name"]]
            result = tool(**tool_call["args"])
            self.checkpointer.append(
                thread_id,
                ToolMessage(
                    content=str(result),
                    tool_call_id=tool_call["id"],
                ),
            )

    return None  # ran out of steps without a final answer
```

That is the whole ReAct pattern:

| Step | In the code |
| --- | --- |
| **Thought** | `self.llm.invoke(messages, tools=...)` |
| **Action** | `tool(**tool_call["args"])` |
| **Observation** | `ToolMessage(content=str(result), tool_call_id=...)` |
| **Answer** | No `tool_calls` → `return ai_message.content` |

A single model turn can request several tools at once. The inner `for` loop runs each one and appends every result before the next model call, so the model sees all observations together.

The `tool_call_id` is how the model matches a result back to its request. Without it, a multi-tool turn would be ambiguous.

If `max_steps` is exhausted, `invoke()` returns `None`. The UI warns and saves no answer, but the partial turn stays in the checkpointer and will be part of the next question's history. That is a useful debugging detail, not a bug you want to ignore.

---

## 5. Wiring it into Streamlit

### `build_agent()`

```python
def build_agent(model: str, base_url: str, db_uri: str):
    llm = ChatOllama(
        model=model,
        base_url=base_url,
        validate_model_on_init=True,
        temperature=0,
        num_ctx=16384,
    )
    db = SQLDatabase.from_uri(db_uri)
    tools = SQLTools(db=db, llm=llm).get_tools() + [duckduckgo_search]
    checkpointer = InMemorySaver()
    agent = DeepAgent(
        model=llm,
        tools=tools,
        system_prompt=INSTRUCTIONS,
        checkpointer=checkpointer,
    )
    return agent, db.get_usable_table_names()
```

`temperature=0` keeps SQL generation deterministic. `validate_model_on_init=True` fails fast if the model is not pulled. `num_ctx=16384` raises Ollama's 4k default so multi-step tool output does not evict the conversation.

### Connect and chat

The sidebar only builds the agent when **Connect** is clicked. On each question, the app slices the new messages out of the checkpointer and passes the question to `invoke()`:

```python
prior_len = len(agent.get_state(thread_id))
try:
    answer = agent.invoke(question, thread_id, max_steps)
except Exception as e:
    st.exception(e)

full_history = agent.get_state(thread_id)
trajectory = [msg for msg in full_history[prior_len:] if msg.type != "system"]
```

If an exception occurs, the app displays it and does not save an assistant message. If the loop returns `None`, it shows a warning about the step limit.

### Rendering the trajectory

`render_trajectory()` colors each message type:

- **Human** — blue badge
- **Tool result** — green badge
- **Tool call** — orange badge
- **AI text** — violet badge

That is the ReAct loop made visible in the UI. The same messages the model saw are the ones you can inspect.

---

## 6. Tracing: one turn, one trace

The file enables tracing once:

```python
mlflow.set_tracking_uri("sqlite:///data/mlflow.db")
mlflow.set_experiment("02_deep_agent_detail")
mlflow.langchain.autolog()
```

`autolog()` alone starts a new top-level trace at every `llm.invoke()` call inside the loop. There is no LangGraph run to nest them under, so a question that takes three model calls produces three separate root traces.

The decorator fixes that:

```python
@mlflow.trace(name="DeepAgent.invoke", span_type="AGENT")
def invoke(self, question, thread_id, max_steps):
    ...
```

Now each turn gets one parent `AGENT` span, and every model call nests underneath it. In practice, a three-tool question went from three root traces to one trace with three nested spans.

One trace per turn, not per model call — which is what you actually want when debugging an agent.

---

## 7. Failure modes worth knowing

| Symptom | Cause | Fix |
| --- | --- | --- |
| No answer, warning about steps | `invoke()` hit `max_steps` and returned `None` | Raise the slider or simplify the question; remember the partial turn stays in memory |
| `KeyError` on a tool name | `tools_by_name` and the schema list disagree | Build both from the same `tools` list |
| SQL error text in the answer | `run_no_throw()` returned the database error | Let the model retry; improve the prompt if it keeps happening |
| Threads vanish after restart | `InMemorySaver` is process-local | Use a persistent checkpointer for real sessions |
| Trajectory starts with the system prompt | New-thread slicing did not filter `system` | Keep the `msg.type != "system"` filter |
| Context fills up | Every loop resends the full history | Keep `num_ctx` high or summarize older turns |
| Model not found | Wrong platform tag | `qwen3.5:4b` on Windows/Linux, `-mlx` on Apple Silicon |

The biggest lesson is that an agent framework is mostly plumbing. Once you write the plumbing yourself, the behavior stops being mysterious.

---

## 8. What to try next

- **Add a tool.** Write one function with a docstring and a type hint, append it to `tools`, and it appears in the schema automatically.
- **Swap the memory.** Replace `InMemorySaver` with a SQLite-backed store and keep the same three-method interface.
- **Stream the loop.** Yield each `AIMessage` and `ToolMessage` as it is appended, instead of waiting for the final answer.
- **Test the schema builder.** Assert that `ModelTools.schemas([sql_db_schema])` produces the expected JSON.
- **Compare the two agents.** Run the same question through `01_deep_agent.py` and `02_deep_agent_detail.py` and compare their MLflow traces.

The point is not that frameworks are bad. `create_deep_agent` is the right choice when you want to ship. The explicit version is the right choice when you want to understand what you are shipping.

And once you have read it, the agent really is just a `for` loop: ask the model, run the tools it requests, append the results, and stop when it answers.
