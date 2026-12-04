"""The agent's tools as MCP servers (weeks 3-4, decision 9).

- dsagent-data     profile_dataset, check_metrics, check_report   (pure Python, no LLM)
- dsagent-sandbox  run_python, describe_sandbox                    (Docker, no network)

Run them with `dsagent mcp data` / `dsagent mcp sandbox` (stdio) for any MCP client, or let
`dsagent run --tools mcp` start them and route the agent's tool calls through them
(dsagent.mcp_servers.client).
"""
