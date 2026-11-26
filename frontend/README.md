
# ATLAS AI — Frontend

Autonomous Research Intelligence Platform

Version: 0.8.0

## Overview

The ATLAS AI frontend provides a unified browser-based
interface for local AI research and analysis.

It communicates with the Python FastAPI backend through
the Vite development proxy.

## Technology Stack

- React
- TypeScript
- Vite
- Lucide React
- CSS
- ESLint

## Workspaces

1. Command Centre
2. Research Studio
3. Agent Orchestration
4. Document Library
5. Semantic Retrieval
6. Academic Discovery
7. Evidence Intelligence
8. Research Archive
9. Diagnostics
10. Configuration

## Installation

```cmd
npm ci
```

## Development

```cmd
npm run dev
```

Frontend address:

http://127.0.0.1:5173

Backend address:

http://127.0.0.1:8001

The FastAPI backend must be running for research
and system functionality.

## Validation

```cmd
npm run lint
npm run build
```

## Production Build

The compiled frontend is generated inside `dist/`.

The development proxy is not a production API
routing solution. A production deployment requires
appropriate backend routing and security configuration.

## Privacy

Research persistence and external academic requests
require explicit confirmation.

The frontend does not provide independent factual
verification of AI-generated research.

Configuration inspection is read-only.

## Documentation

See the root README.md for system architecture,
REST API reference, installation instructions,
testing information and known limitations.
