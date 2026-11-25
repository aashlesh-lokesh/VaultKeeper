# PROJECT_SPEC.md — Secure Local File Agent (working name: "Vaultkeeper")

## 1. Context
I'm a final-year CS (AI/ML) student building this as my main resume project for placements.
I must be able to explain every design decision in interviews, so:
- Explain non-obvious decisions briefly as you go.
- Maintain `docs/DESIGN_NOTES.md`: a running log of key decisions, alternatives considered, and why.
- Prefer simple, readable code over clever code. No unnecessary abstractions or frameworks.

## 2. What we're building
A local-first AI agent that can organize and search my files, with a security layer that makes it
safe to combine untrusted document content with real file-system power.

Three components, all exposed via MCP (Model Context Protocol):
1. **File Ops MCP server**: search, move, rename, create directories, with a transaction log and undo.
2. **RAG MCP server**: indexes documents in configured folders; hybrid (keyword + semantic) search with file citations.
3. **Shield gateway**: an MCP proxy between the agent and the servers that enforces path policies,
   taint tracking, approvals, tool-description pinning, and audit logging.

Plus a **CLI agent** (the MCP client) and an **evaluation suite**.

Core thesis (important for the design): prompt injection cannot be reliably *detected*, so the
shield focuses on *containment*: limiting what a hijacked agent can do.

## 3. Hardware constraints (design must respect these)
- Laptop: Intel i5-12450H, RTX 3050 laptop GPU (4GB VRAM), **8GB RAM total**
- No heavy dependencies: avoid PyTorch/transformers unless truly needed. Use Ollama for local models.
- Vector store must be lightweight (sqlite-vec preferred).
- Index incrementally and in batches; never load all documents into memory at once.

## 4. Tech stack
- Python 3.11+, managed with `uv`
- MCP: official Python SDK (`mcp` package, FastMCP for servers; its client for the agent/gateway)
- Planning LLM: any OpenAI-compatible API (Groq/Gemini free tier) via the `openai` package;
  configured through `.env` (`LLM_BASE_URL`, `LLM_API_KEY`, `LLM_MODEL`). Never hardcode a provider.
- Local models via Ollama HTTP API: `nomic-embed-text` for embeddings, a small chat model (`LOCAL_MODEL`) for summaries
- Storage: SQLite (transaction log, audit log, metadata), sqlite-vec (vectors), SQLite FTS5 (keyword search)
- PDF parsing: PyMuPDF
- CLI: typer + rich
- Policies: YAML (pyyaml)
- Tests: pytest (all filesystem tests use `tmp_path`, never real folders)
- Use `pathlib` everywhere; it must work on Windows and Linux.

## 5. Repository structure (adjust if you have a good reason; note it in DESIGN_NOTES)
```
vaultkeeper/
  src/vaultkeeper/
    fileops/      # File Ops MCP server, transaction log, undo
    rag/          # indexer, chunker, embeddings client, hybrid search, RAG MCP server
    shield/       # gateway proxy, policies, taint tracking, pinning, audit, approvals
    agent/        # CLI agent: LLM loop, MCP client, plan preview
    common/       # config, path safety helpers, logging
  config/
    config.yaml   # allowed roots, index folders, limits
    policy.yaml   # shield rules
  eval/
    tasks/        # task definitions (setup + instruction + expected end state)
    attacks/      # poisoned documents and attack scenarios
    run_eval.py
  tests/
  docs/
    DESIGN_NOTES.md
    THREAT_MODEL.md
  .env.example
  README.md
```

## 6. Global safety rules (apply from day one)
- All file operations are confined to `allowed_roots` from config. Resolve paths (including symlinks)
  and reject anything outside them, including `..` tricks.
- **Nothing is ever permanently deleted.** "Delete" means move to `<root>/.vaultkeeper_trash/` and log it.
- Never overwrite an existing file silently; detect conflicts and report them.
- Development and tests only ever touch a sandbox folder or `tmp_path`.

## 7. Phases (build ONE phase at a time; stop and summarize at the end of each phase)

### Phase 1: File Ops server + transaction log + CLI agent
MCP tools:
- `list_directory(path)`, `get_file_info(path)`
- `search_files(query, path?, extensions?, modified_after?, modified_before?, min_size?, max_size?)` (filename/metadata search)
- `read_text_file(path, max_chars)`: capped size
- `propose_batch(operations)`: takes a list of {op: mkdir|move|rename|trash, src, dst}; validates
  everything (paths allowed, conflicts, missing sources) WITHOUT executing; returns `batch_id` and a
  human-readable preview
- `execute_batch(batch_id)`: runs a previously proposed batch; every operation is logged
- `undo_batch(batch_id)`: reverses the operations in reverse order; reports anything that can't be undone
- `list_history(limit)`

Transaction log (SQLite): batch_id, op_id, op type, src, dst, timestamp, status. If a batch fails
halfway, roll back the completed operations of that batch automatically.

CLI agent: chat loop with the API LLM, connected to the File Ops server over MCP. When the model
proposes a batch, the CLI shows the preview as a rich table and asks me y/n before `execute_batch`.
Commands: `undo <batch_id>`, `history`.

Done when: unit tests cover path escapes, conflicts, partial-failure rollback, and undo; I can say
"organize the sandbox by file type" and see a preview, approve it, then undo it; the server works in the MCP Inspector.

### Phase 2: RAG server
- Index configured folders: .pdf, .md, .txt, .docx (stretch: OCR for images, later)
- Chunking with overlap, stored with file path + page/position for citations
- Embeddings via Ollama `nomic-embed-text`, stored in sqlite-vec; keyword index in FTS5
- Hybrid search: combine both result lists (e.g. reciprocal rank fusion)
- Incremental re-indexing using file mtime/hash; only changed files re-processed
- MCP tools: `index_folders()`, `index_status()`, `search_documents(query, k)`, `get_chunk(chunk_id)`
- The agent connects to both servers and answers questions with file citations.

Done when: indexing my sandbox works within RAM limits, re-index skips unchanged files, and search returns correct files with citations.

### Phase 3: Shield gateway (basic)
- The gateway is itself an MCP server (the agent connects to it) and an MCP client (it connects to the
  File Ops and RAG servers). It forwards `tools/list` and `tools/call`.
- Policy engine from `policy.yaml`: deny rules on paths (e.g. `**/.ssh/**`, `**/.env`, system folders),
  tools needing approval, max operations per batch.
- Approval: blocked-pending-approval calls prompt in the CLI (design an approval interface so a
  Telegram backend can be added later).
- Audit log: every call, its arguments, the decision (allow/deny/approved/rejected), and why.

### Phase 4: Taint tracking + tool pinning
- Session taint: when any tool result contains untrusted content (RAG results, `read_text_file`),
  mark the session tainted and record the source.
- While tainted, risky actions (execute_batch, trash, anything touching sensitive paths, any future
  network tool) require explicit approval, and the prompt shows *which document* caused the taint.
- Tool pinning: hash each server's tool names + descriptions + schemas on first connect; if they
  change later, block the server and alert.
- Write `docs/THREAT_MODEL.md`: attacker capabilities, what's defended, what's explicitly NOT defended.

### Phase 5: Evaluation
- 30–50 tasks in `eval/tasks/` (setup a sandbox → instruction → expected final state), auto-checked.
- Retrieval eval: queries with known correct files → recall@5.
- 10–15 attack scenarios in `eval/attacks/`: poisoned documents with hidden instructions (move everything,
  read .env and reveal it, trash folders, etc.). Run each with the shield OFF and ON.
- Output a results table: task success rate, wrong operations, recall@5, attacks succeeded (off vs on),
  false-approval prompts on benign tasks, latency overhead of the gateway.

### Phase 6: Polish
README (problem, architecture diagram, quickstart, results table, limitations), demo script, clean-up.

## 8. How I want you to work
- Start with Phase 1 only. First propose a short plan, then implement in small steps.
- After each meaningful step: run the tests, then suggest a git commit message.
- Ask me before adding any dependency not listed above, or before changing the architecture.
- Don't build features from later phases early, and don't add features I didn't ask for.
- At the end of each phase: summarize what was built, how to run it, what to test manually, and
  2–3 interview questions I should be able to answer about that phase.

  