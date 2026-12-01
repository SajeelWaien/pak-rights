# Batched clarification flow

The legal assistant uses a bounded intake step before retrieval. The model
decides whether a focused answer depends on facts the user has not supplied.
When it does, it returns **all material questions in one batch**, the user
answers once, and the assistant answers the original question. The flow is the
same for the web API and WhatsApp.

## State machine

```
no pending state
    |
    | user question
    v
intake decision
    |
    +-- no useful question --------------------------> answer with RAG
    |
    +-- urgent / user declined ---------------------> answer with RAG + guidance
    |
    +-- 1-3 material questions
             |
             | save pending questions, remember the question + assistant message
             v
       clarification message
             |
             | user replies once
             v
       extract answers (no second batch)
             |
             +-- user changed topic -----------------> discard old state, run a new intake
             |
             +-- same topic / partial / declined ----> answer with RAG + case context
```

There is exactly **one clarification round per matter**. On the reply turn the
code ignores any request to ask more questions; the pending questions are
converted into case context for the answer prompt. A genuinely unrelated new
legal question discards the old pending state and may start its own round.

## When the model asks

For case-specific questions, the gate uses a clarify-first default. If a
missing fact could make the answer more specific about rights, obligations,
eligibility, amounts, options, applicable law, procedure, or next steps, it
should ask the smallest useful question—even if a broad overview is possible.
It answers directly when the request is already specific enough for a focused
answer or explicitly asks for general information that does not depend on
personal facts. The gate does not ask:

- general law, definition, punishment, or procedure questions explicitly
  asked without personal application;
- for details that only add colour;
- for facts already supplied;
- for personal data such as CNIC/NIC, phone, email, address, names, account or
  passport numbers, or documents;
- when the user is in an urgent situation, such as an arrest, detention,
  violence, a threat, or an imminent hearing or deadline;
- when the user says "just answer", "I don't know", "skip", or `/answer`.

Validation runs after the model response. Questions that are too long, contain
more than one question mark, duplicate another question, or request personal
data are removed. At most `CLARIFICATION_MAX_QUESTIONS` are kept. If no valid
question remains, the assistant answers normally.

The rendered message is produced by code, not by the model, so the wording is
consistent:

```
To give you a focused answer, I need a few details:

1. Which province is the rented property in?
2. Was there a written tenancy agreement?

Please reply in one message, using the numbers. If you're unsure about any, just say so.
```

A single question is rendered without a numbered list.

## Answer path

The final answer receives a case context containing the original question, the
questions that were asked, the user's reply, and the extracted facts. A custom
condense prompt includes the same context so retrieval sees the complete
matter, not just a one-word reply such as "Punjab". The chat system prompt tells
the model to answer now, state assumptions for missing facts, and not ask
another question.

Incomplete replies and refusals are answered on a best-effort basis. The answer
guidance names the missing facts and tells the model not to ask them again.

## Brief mode

Prefix a request with `/brief` on WhatsApp or on either web endpoint:

```
/brief My landlord is refusing to return my security deposit.
```

The modifier is stripped before the intake gate. Brief mode targets an answer
body of about 400 words, with a hard ceiling of 3,700 characters, leaving room
under the 4,096-character WhatsApp message limit. The model is told to lead with
a direct answer, use at most five short points, avoid tables and long quotations,
and not add its own "Sources" section. Source references are appended by the
application. If the body and sources together exceed 4,096 characters, the
existing splitter sends the remainder as a following message. Nothing is
truncated.

If the request needs clarification, the brief preference is stored with the
pending round and applies to the final answer even when the reply does not
repeat `/brief`. A clearly unrelated new topic starts a fresh round and is brief
only when that new message also includes `/brief`.

`BRIEF_MAX_TOKENS` (default `2000`) caps model generation for brief requests as
a runaway guard. It is deliberately high enough for a normal brief answer; the
prompt remains the primary length control. Set it to `0` to disable the guard.
Normal requests keep the model default.

## Web API

`POST /chat` is now stateful. Clients must persist `conversation_id` and send it
with the next request. If omitted, the server generates one and returns it.

Clarification response:

```json
{
  "answer": "To give you a focused answer, I need a few details:\n\n1. ...\n\nPlease reply in one message, using the numbers.",
  "sources": [],
  "status": "clarification",
  "clarification_questions": [
    "Which province is the rented property in?",
    "Was there a written tenancy agreement?"
  ],
  "conversation_id": "…"
}
```

Normal answer:

```json
{
  "answer": "…",
  "sources": [{"file": "Act.pdf", "page": 3, "score": 0.91}],
  "status": "answer",
  "clarification_questions": [],
  "conversation_id": "…"
}
```

`POST /chat/stream` emits events in this order for a clarification:

```
conversation  { conversation_id }
clarification { questions: [...], message: "..." }
token         { text: "..." }
sources       { sources: [] }
done
```

The rendered message is also streamed as one token event, so clients that only
understand `token` events continue to display the question. New clients can use
the `clarification` event for styling or to show a numbered prompt.

`/answer` skips clarification. If a pending round exists, it produces a
best-effort answer without further questions.

Both `/chat` and `/chat/stream` accept `/brief` as a leading modifier. A
`/brief` with no question returns HTTP 400.

## WhatsApp

The same `prepare_turn` step runs before RAG. The user first receives a brief
waiting notice while intake runs. If clarification is needed, the assistant
then sends one plain-text message with all questions. On the answer turn the
assistant receives the original question and the user's reply as case context.

- `/new` clears pending clarification state for the old conversation and starts
  a new conversation ID. It can be sent by itself or prefixed to the first
  question (for example, `/new My landlord keeps my deposit?`).
- `/brief <question>` enables brief mode. `/brief` without a question returns a
  short usage message.
- `/answer`, "just answer", "I don't know", and "skip" produce a best-effort
  answer without another batch.
- The waiting notice is sent before intake, whether the assistant will ask a
  clarification question or generate a full answer.
- Responses are still split at 4,096 characters and a `Sources:` list is
  appended when retrieval returns documents.
- Messages from one WhatsApp conversation are serialized with a process-local
  lock so two messages cannot both be treated as the reply to one round.

## State

Pending rounds live in a separate SQLite database:

```
storage/clarification.sqlite3
```

Schema:

```sql
CREATE TABLE clarification_sessions (
    conversation_id TEXT PRIMARY KEY,
    original_question TEXT NOT NULL,
    questions_json TEXT NOT NULL,
    brief INTEGER NOT NULL DEFAULT 0,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL
);
```

The database uses WAL mode. Existing databases created before brief mode are
migrated automatically by adding the `brief` column. Pending state expires after
`CLARIFICATION_STATE_TTL_HOURS` hours. State is deleted only after an answer is
successfully generated, so a failed RAG call can be retried. The old
`clarification_state` table in `storage/chat_history.db` is unused and left
untouched.

## Configuration

| Variable | Default | Notes |
|---|---|---|
| `CLARIFICATION_MAX_QUESTIONS` | `3` | `0` disables the intake step; allowed range `0-5`. |
| `CLARIFICATION_STATE_TTL_HOURS` | `24` | Pending state lifetime. |
| `CLARIFICATION_DB_PATH` | `./storage/clarification.sqlite3` | State database path. |
| `BRIEF_MAX_TOKENS` | `2000` | Output-token guard for `/brief` requests; `0` disables it. |

The intake decision and reply extraction use the same model as the selected
chat request with `temperature=0` and a small output cap. No additional
dependencies are required.

## Failure behavior

- Gate failure or invalid model output: answer normally.
- Reply extraction failure: answer using the raw reply and an explicit
  uncertainty instruction.
- Memory write failure on a clarification turn: roll back the pending state
  and answer normally.
- Store failure: answer normally.
- RAG failure after a pending reply: keep the pending state and return an error.

## Operational note

The conversation lock is process-local. The service is expected to run as a
single uvicorn process. If it is scaled to multiple processes or replicas,
replace the lock with a database lease or queue so turns for one conversation
cannot race across workers.
