# AgentLightning System Flow Chart

## Complete Data Flow Architecture

## Detailed Step-by-Step Flow

### Phase 1: Task Distribution
```
1. Client polls server: GET /task
   └─ SERVER INFO: "GET /task HTTP/1.1" 200 OK

2. Server returns task with metadata:
   └─ Task ID: rollout-d0c6cde8-ad34-4765-9a73-a4bb674b8c46
   └─ Resources ID: res-bbeeea81-c4f3-4f51-a661-fab800c0624b

3. Client fetches resources: GET /resources/{id}
   └─ [INFO] Fetched and cached resources for ID: res-bbeeea81...
```

### Phase 2: Agent Initialization
```
4. Runner starts rollout execution
   └─ Creates CalcAgent instance
   └─ Initializes MCP workbench with calculator server

5. Agent creates OpenAI client pointing to vLLM server
   └─ model_client = OpenAIChatCompletionClient(base_url=vllm_endpoint)
```

### Phase 3: LLM Interaction & Tool Usage
```
6. Agent sends initial prompt to vLLM:
   └─ POST /v1/chat/completions
   └─ SERVER INFO: "POST /v1/chat/completions HTTP/1.1" 200 -
   └─ (PatchedvLLMServer pid=2198129) processes request

7. Agent discovers available tools:
   └─ Processing request of type ListToolsRequest
   └─ POST /traces HTTP/1.1" 200 - (trace logging)

8. Agent executes calculations:
   └─ Processing request of type CallToolRequest
   └─ More POST /v1/chat/completions calls for reasoning
   └─ Additional POST /traces calls for instrumentation

9. Agent generates final answer:
   └─ Final POST /v1/chat/completions for answer formatting
   └─ Evaluates against ground truth
```

### Phase 4: Result Submission
```
10. Rollout completion:
    └─ answer: 35 ground_truth: 5 reward: 0.0
    └─ [INFO] Completed in 4.69s. Reward: 0.0

11. Submit results to server:
    └─ POST /rollout HTTP/1.1" 200 OK
    └─ SERVER: Rollout received and stored: rollout-d0c6...

12. Progress tracking:
    └─ [INFO] Progress: 1/unlimited
    └─ SERVER: Completed 1/500 tasks...
```

## Process Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                    Host Machine                                 │
│                                                                 │
│  ┌─────────────────┐  ┌─────────────────┐  ┌─────────────────┐ │
│  │ Process-2196451 │  │ Process-2193271 │  │ Process-2198129 │ │
│  │                 │  │                 │  │                 │ │
│  │ AgentLightning  │  │    Client       │  │ PatchedvLLM     │ │
│  │ Server          │  │    Worker       │  │ Server          │ │
│  │ (FastAPI)       │  │                 │  │ (Ray Actor)     │ │
│  │                 │  │ ┌─────────────┐ │  │                 │ │
│  │ Routes:         │  │ │ CalcAgent   │ │  │ OpenAI API:     │ │
│  │ • /task         │  │ │ Runner      │ │  │ /v1/chat/       │ │
│  │ • /resources    │  │ │ Client      │ │  │ completions     │ │
│  │ • /rollout      │  │ └─────────────┘ │  │                 │ │
│  └─────────────────┘  └─────────────────┘  └─────────────────┘ │
│           │                     │                     │        │
└───────────┼─────────────────────┼─────────────────────┼────────┘
            │                     │                     │
            │ HTTP                │ HTTP                │
            │ :9999               │ :vllm_port          │
            │                     │                     │
      ┌─────────────────────────────────────────────────────┐
      │              Network Communication                  │
      │                                                     │
      │  Task Polling ←→ Resource Fetching ←→ LLM Requests  │
      │  Rollout Submission     Caching      Tool Execution │
      └─────────────────────────────────────────────────────┘
```

## Key Observations from Logs

1. **Multiple LLM calls per task**: Each calculation requires 2-3 `/v1/chat/completions` requests
2. **Tool integration**: MCP calculator tools for actual math operations
3. **Tracing instrumentation**: `/traces` endpoint captures detailed execution
4. **Resource caching**: Resources fetched once and cached by ID
5. **Distributed processes**: Three separate processes handling different responsibilities
6. **Continuous polling**: Client immediately polls for next task after submission

This architecture enables scalable distributed RL training with proper separation of concerns between task coordination, agent execution, and LLM inference.
