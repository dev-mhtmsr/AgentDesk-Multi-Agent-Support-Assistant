# Example Conversation

This shows all three routing paths in a single session (thread_id keeps
memory across turns via LangGraph's checkpointer).

```
AgentDesk — Multi-Agent Support Assistant
Type 'exit' to quit.

You: What's your warranty policy on the smart hub?

[intent: retrieval]
AgentDesk: AgentDesk hardware carries a 24-month warranty covering
manufacturing defects under normal use [warranty_policy.md]. It doesn't
cover accidental damage, liquid exposure, or unauthorized repairs
[warranty_policy.md]. You can extend coverage by 12 or 24 months at
checkout, which also includes one free accidental-damage replacement
[warranty_policy.md].

You: Can you check order ORD-1002?

[intent: ticketing]
AgentDesk: Order ORD-1002 (AgentDesk Motion Sensor, 2-pack) for Rahul Verma
is currently in processing, with an estimated 5 days until delivery.

You: My hub keeps disconnecting from wifi, please open a ticket

[intent: ticketing]
AgentDesk: I've opened ticket #14 for your Wi-Fi disconnection issue at
normal priority. Our support team will follow up with troubleshooting steps.

You: That's not good enough, this has happened 3 times this week, please escalate ticket 14

[intent: escalation]
AgentDesk: I've escalated ticket #14 to our on-call support team with
urgent priority, noting this is a recurring issue (3 times this week).
You should hear back shortly.
```

## What this demonstrates

- **Supervisor routing** — the same session moves between retrieval,
  ticketing, and escalation nodes based on intent classification, without
  the user ever specifying which "mode" they're in.
- **Grounded retrieval** — the first answer cites specific source files
  from the hybrid-search + reranked context, not the model's own knowledge.
- **Dynamic MCP tool use** — `lookup_order`, `create_ticket`, and
  `escalate_ticket` are not hardcoded function calls; they're discovered
  from the MCP server at runtime and bound to the LLM via LangChain's
  `bind_tools`.
- **Multi-turn state** — the escalation call references ticket #14 created
  two turns earlier, carried via LangGraph's `MemorySaver` checkpointer.
