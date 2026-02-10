# Infineon Agentic Bug Hunter

Production-ready multi-agent system for automated bug detection in RDI (Runtime Device Interface) code.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       ORCHESTRATOR                              │
│                                                                 │
│  ┌─────────────┐   ┌─────────────────┐   ┌──────────────────┐  │
│  │ Data Loader │──▶│  Bug Detector   │──▶│    Explainer     │  │
│  │(samples.csv)│   │     Agent       │   │      Agent       │  │
│  └─────────────┘   └────────┬────────┘   └────────┬─────────┘  │
│                             │                     │             │
│                             ▼                     ▼             │
│                    ┌────────────────────────────────────┐       │
│                    │          MCP Client                │       │
│                    │   (Document Retrieval via SSE)     │       │
│                    └────────────────────────────────────┘       │
└─────────────────────────────────────────────────────────────────┘
                              │
                              ▼
              ┌───────────────────────────────────┐
              │     MCP SERVER (Port 8003)        │
              │     search_documents tool         │
              │     2765 indexed documents        │
              └───────────────────────────────────┘
```

## Quick Start

### 1. Install Dependencies

```bash
cd code
pip install -r requirements.txt
```

### 2. Start MCP Server (in separate terminal)

```bash
cd infy/server
python mcp_server.py
```

### 3. Set API Key (optional, for LLM explanations)

```bash
# Windows
set GEMINI_API_KEY=your_api_key_here

# Linux/Mac
export GEMINI_API_KEY=your_api_key_here
```

### 4. Run Bug Hunter

```bash
cd code
python main.py
```

### 5. Check Output

Output will be saved to `output.csv` with columns:
- **ID**: Unique identifier
- **Bug Line**: Exact line number containing the bug
- **Explanation**: Generated explanation of the bug

## Components

| File | Description |
|------|-------------|
| `main.py` | Orchestrator - coordinates the pipeline |
| `bug_detector.py` | Bug Detector Agent - finds bug line |
| `explainer.py` | Explainer Agent - generates explanations |
| `mcp_client.py` | MCP Client - connects to documentation server |
| `config.py` | Configuration settings |

## Evaluation Criteria

- **Accuracy of Bug Detection (40%)**: Diff-based + pattern matching
- **Bug Explanations (30%)**: LLM + MCP documentation references
- **Agents/MCP Utilization (30%)**: Multi-agent with MCP integration

## Command Line Options

```bash
python main.py --help

Options:
  -i, --input   Path to input CSV file
  -o, --output  Path to output CSV file
  --no-mcp      Disable MCP server usage
  -v, --verbose Enable verbose logging
```
