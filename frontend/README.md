# SupplyGraph dashboard

React 19 + TypeScript + Vite + Tailwind CSS 4 + React Flow (`@xyflow/react`) + Recharts.
It only displays data from the FastAPI backend; it contains no predictions or analytics of its own.

```bash
npm ci
npm run dev       # http://localhost:5173, proxies /api -> http://127.0.0.1:8000 (override with SUPPLYGRAPH_API)
npm run build     # type-check + production build into dist/
npm run lint      # oxlint
```

Start the API first (see the root [README](../README.md)). Pages: Overview, Network, Supplier risk, Inventory,
Simulation, Model evaluation. Structure: [docs/architecture.md](../docs/architecture.md#6-frontend-frontend).
