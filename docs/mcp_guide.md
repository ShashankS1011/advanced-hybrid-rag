# MCP Server Setup Guide

`hybrid-rag` includes a zero-dependency stdio Model Context Protocol (MCP) server that exposes document retrieval and citation verification tools to AI coding assistants and desktop clients.

## Available Tools

- `list_documents`: Lists indexed documents currently loaded in the retrieval store.
- `query_documents`: Runs hybrid retrieval over indexed documents and returns ranked chunks with metadata.
- `verify_citations`: Verifies claims or citations against the indexed source documents.

## Running the Server via CLI

Start the stdio MCP server by passing one or more document paths:

```bash
hybrid-rag mcp /path/to/docs
```

You can also pass multiple files or directories:

```bash
hybrid-rag mcp ./docs ./notes/architecture.md
```

### Retrieval-Only Fallback Mode

If no LLM API key is configured in your environment, the server automatically runs in **retrieval-only fallback mode**. In this mode:

- `list_documents` and `query_documents` continue to work locally without external API calls.
- Retrieval results return raw matching passages and source references directly to the host client (such as Claude Desktop, Cursor, or VS Code) so the client's own model can synthesize the final answer.

## Client Configuration

### Claude Desktop

Add the following entry to your `claude_desktop_config.json` file:

- **macOS:** `~/Library/Application Support/Claude/claude_desktop_config.json`
- **Windows:** `%APPDATA%\Claude\claude_desktop_config.json`

```json
{
  "mcpServers": {
    "hybrid-rag": {
      "command": "hybrid-rag",
      "args": ["mcp", "/absolute/path/to/your/documents"]
    }
  }
}
```

### Cursor

Add the server configuration to `.cursor/mcp.json` in your project root (or `~/.cursor/mcp.json` globally):

```json
{
  "mcpServers": {
    "hybrid-rag": {
      "command": "hybrid-rag",
      "args": ["mcp", "/absolute/path/to/your/documents"]
    }
  }
}
```

### VS Code

Add the server configuration to `.vscode/mcp.json` in your workspace:

```json
{
  "servers": {
    "hybrid-rag": {
      "type": "stdio",
      "command": "hybrid-rag",
      "args": ["mcp", "/absolute/path/to/your/documents"]
    }
  }
}
```
