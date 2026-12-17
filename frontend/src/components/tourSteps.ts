import type { Tab } from '../App'

export interface TourStep { tab: Tab; target: string; title: string; body: string }

// Every step points at a real panel (data-tour="…"); the tour switches tab for you and highlights it.
export const TOUR: TourStep[] = [
  { tab: 'overview', target: 'week', title: 'Pick the snapshot week',
    body: 'Everything on every tab is computed as of the end of this week. Weeks without 4 weeks of history are disabled because the model needs that much context.' },
  { tab: 'overview', target: 'kpi-flagged', title: 'The one number to watch',
    body: 'Suppliers whose GNN risk is above the alert threshold chosen on the validation weeks. Click any tile to jump to its detail.' },
  { tab: 'overview', target: 'top-risk', title: 'Ranked risk, not a forecast you can bank',
    body: 'The model is uncalibrated and trained on synthetic data, so read these as a ranking. "Simulate" sends a supplier straight to the what-if engine.' },
  { tab: 'network', target: 'network-graph', title: 'The supply network',
    body: 'Five tiers, left to right. Click a supplier to trace everything downstream of it; switch the shading between GNN risk rank and demand exposure.' },
  { tab: 'risk', target: 'risk-table', title: 'Every supplier, three horizons',
    body: 'Probability that a new disruption starts within 1, 2 or 3 weeks. Search, filter to flagged only, and click a row to see its history.' },
  { tab: 'risk', target: 'risk-trend', title: 'Risk over time',
    body: 'Each point is a forecast made with data up to that week only, so you can see whether the model warned early.' },
  { tab: 'gnn', target: 'gnn-pipeline', title: 'Inside the GNN, live',
    body: 'One real forward pass: input features → per-type encoder → HGT message passing → GRU memory over 4 weeks → risk head. Stages light up in order; hover any cell for its value.' },
  { tab: 'gnn', target: 'gnn-controls', title: 'Replay or play through time',
    body: 'Replay forward pass reruns the animation. Play weeks re-runs the real model week by week; watch the cells and probabilities change.' },
  { tab: 'gnn', target: 'gnn-neighbours', title: 'Does the graph matter?',
    body: 'Each neighbour\'s messages are removed and the model is re-run. Tiny numbers are an honest result: for most suppliers the trained model leans on the supplier\'s own signals.' },
  { tab: 'inventory', target: 'inventory-chart', title: 'Inventory exposure',
    body: 'Days of cover = stock on hand ÷ recent daily demand. Status always shows as icon + label, never colour alone.' },
  { tab: 'simulation', target: 'sim-form', title: 'What if a supplier fails?',
    body: 'Choose a supplier, how much capacity it loses and for how long. Try SUP_0028 at 100% for 56 days with an 84-day horizon to see a stockout.' },
  { tab: 'simulation', target: 'sim-runs', title: 'Deterministic, stored, repeatable',
    body: 'Runs are flow arithmetic, not predictions, and are saved in PostgreSQL. Open one to compare normal, disrupted and mitigated scenarios.' },
  { tab: 'metrics', target: 'metrics-banner', title: 'How good is the model, honestly',
    body: 'Offline test results on synthetic data. The GNNs beat random ranking but not clearly the tabular baselines; the page says so.' },
  { tab: 'metrics', target: 'tour-button', title: 'That is the tour',
    body: 'Restart it any time from here. Arrow keys move between steps; Esc closes.' },
]
