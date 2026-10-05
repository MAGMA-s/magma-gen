import { memo, useEffect, useMemo, useRef, useState } from 'react';
import { createRoot } from 'react-dom/client';
import { ReactFlow, Handle, Position, Controls, type Node, type NodeProps, type ReactFlowInstance } from '@xyflow/react';
import dagre from '@dagrejs/dagre';
import '@xyflow/react/dist/style.css';
import './style.css';
import StagePanel from './StagePanel';
import NodePanel from './NodePanel';
import { CommandRejected, sendCommand, type Command, type InterventionSubmission } from './control';
import { stageLabel, type Stage, statusLabels, type GraphNode, type GraphUpdate, type ControlStatus } from './types';

type Circle = Node<{ label: string; status: string; coached: boolean }, 'circle'>;
const CircleNode = memo(({ data, selected }: NodeProps<Circle>) => <div className={`circle ${data.status} ${selected ? 'selected' : ''}`} title={`${data.label} · ${statusLabels[data.status] ?? data.status}`}>
  <Handle type="target" position={Position.Left} />{data.label}<Handle type="source" position={Position.Right} />
  {data.coached && <span className="coach-label">coached</span>}
</div>);
const nodeTypes = { circle: CircleNode };

interface Run { control?: ControlStatus | null; generation: string; id: string; name: string; status: string; scenario: string; target: string; reason?: string }

function App() {
  const [runs, setRuns] = useState<Run[]>([]);
  const [runId, setRunId] = useState('');
  const [sessionId] = useState(() => crypto.randomUUID());
  const [coachRunId, setCoachRunId] = useState<string | null>(null);
  const [coachConfirmed, setCoachConfirmed] = useState(false);
  const [modePending, setModePending] = useState(false);
  const [controlError, setControlError] = useState('');
  // Keep accepted and in-flight corrections when the node panel is closed.
  const submissionsRef = useRef(new Map<string, InterventionSubmission>());
  const [submissions, setSubmissions] = useState(new Map<string, InterventionSubmission>());

  async function submitIntervention(command: Command) {
    const targetRun = runId;
    const key = `${targetRun}:${command.node_id}`;
    const previous = submissionsRef.current.get(key);
    if (previous?.status === 'sending' || previous?.status === 'accepted') return;
    submissionsRef.current.set(key, { command, status: 'sending' });
    setSubmissions(new Map(submissionsRef.current));
    try {
      await sendCommand(targetRun, command);
      submissionsRef.current.set(key, { command, status: 'accepted' });
    } catch (error) {
      submissionsRef.current.set(key, {
        command, status: 'failed', message: error instanceof Error ? error.message : String(error),
        retryCommandId: error instanceof CommandRejected ? undefined : command.command_id,
      });
    }
    setSubmissions(new Map(submissionsRef.current));
  }
  const coachLocked = modePending || coachConfirmed;
  const liveRun = runs.find(run => run.status === 'running');
  const coachUnavailable = !liveRun ? 'Aucune génération active'
    : !liveRun.control?.available || !liveRun.control.accepting ? liveRun.control?.reason || 'Coach indisponible'
    : liveRun.control.session_id && liveRun.control.session_id !== sessionId ? 'Un autre onglet est en mode Coach' : '';

  async function toggleCoach() {
    const target = coachConfirmed ? coachRunId : liveRun?.id;
    if (!target) return;
    setModePending(true); setControlError(''); setCoachRunId(target); setRunId(target);
    try {
      await sendCommand(target, { command_id: crypto.randomUUID(), session_id: sessionId,
        kind: 'coach_mode', enabled: !coachConfirmed });
      setCoachConfirmed(!coachConfirmed);
      if (coachConfirmed) setCoachRunId(null);
    } catch (error) { setControlError(error instanceof Error ? error.message : String(error)); }
    finally { setModePending(false); }
  }

  useEffect(() => {
    if (!coachRunId || (!coachConfirmed && !modePending)) return;
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    let lastPresence = Date.now();
    const controller = new AbortController();
    async function presence() {
      try {
        const response = await fetch(`/api/runs/${encodeURIComponent(coachRunId!)}/coach-presence`, {
          method: 'POST', headers: { 'Content-Type': 'application/json' },
          body: JSON.stringify({ session_id: sessionId }), signal: controller.signal,
        });
        if (response.ok) lastPresence = Date.now();
        if (response.status === 409 && !stopped && !modePending) {
          setCoachConfirmed(false); setCoachRunId(null);
          setControlError('La session Coach a expiré ou le run est terminé.');
          return;
        }
      } catch { /* Presence expires automatically if the connection remains unavailable. */ }
      if (!stopped && Date.now() - lastPresence >= 20000) {
        setCoachConfirmed(false); setCoachRunId(null);
        setControlError('Présence Coach expirée après 20 secondes sans connexion.');
        return;
      }
      if (!stopped) timer = setTimeout(presence, 2000);
    }
    timer = setTimeout(presence, 2000);
    return () => { stopped = true; controller.abort(); clearTimeout(timer); };
  }, [coachRunId, coachConfirmed, modePending, sessionId]);

  const [stages, setStages] = useState<Stage[]>([]);
  const [selectedStage, setSelectedStage] = useState<number | null>(null);
  const [filter, setFilter] = useState('');
  const [catalogError, setCatalogError] = useState('');
  const [refreshRevision, setRefreshRevision] = useState(0);
  async function refresh() {
    try {
      const response = await fetch('/api/refresh', { method: 'POST' });
      if (!response.ok) throw new Error();
      setRuns(await response.json()); setCatalogError('');
      setRefreshRevision(revision => revision + 1);
    } catch { setCatalogError('Impossible d’actualiser les runs'); }
  }
  useEffect(() => {
    let stopped = false;
    let timer: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function catalog() {
      try {
        const response = await fetch('/api/runs', { signal: controller.signal });
        if (!response.ok) throw new Error();
        const values: Run[] = await response.json();
        if (!stopped) { setRuns(values); setCatalogError(''); }
      } catch { if (!stopped) setCatalogError('Viewer inaccessible'); }
      if (!stopped) timer = setTimeout(catalog, 2000);
    }
    void catalog();
    return () => { stopped = true; controller.abort(); clearTimeout(timer); };
  }, []);
  useEffect(() => {
    if (coachLocked) return;
    if (!runs.some(run => run.id === runId)) setRunId(runs.find(run => run.status === 'running')?.id ?? runs.at(-1)?.id ?? '');
  }, [runs, runId, coachLocked]);
  const [graph, setGraph] = useState<Map<number, GraphNode>>(new Map());
  const [status, setStatus] = useState('running');
  const [error, setError] = useState('');
  const [selected, setSelected] = useState<number | null>(null);
  const flow = useRef<ReactFlowInstance<Circle> | null>(null);
  const runGeneration = runs.find(run => run.id === runId)?.generation;
  const topology = Array.from(graph.values()).map(node => `${node.id}:${node.parent_id}`).join(',');
  const layout = useMemo(() => {
    const layoutGraph = new dagre.graphlib.Graph().setDefaultEdgeLabel(() => ({}));
    layoutGraph.setGraph({ rankdir: 'LR', ranksep: 100, nodesep: 36, marginx: 55, marginy: 55 });
    const vertices = topology ? topology.split(',').map(pair => pair.split(':')) : [];
    for (const [id] of vertices) layoutGraph.setNode(id, { width: 48, height: 48 });
    const edges = vertices.filter(([, parent]) => parent !== 'null' && layoutGraph.hasNode(parent))
      .map(([id, parent]) => ({ id: `${parent}-${id}`, source: parent, target: id, type: 'smoothstep' }));
    for (const edge of edges) layoutGraph.setEdge(edge.source, edge.target);
    dagre.layout(layoutGraph);
    const positions = new Map(vertices.map(([id]) => {
      const point = layoutGraph.node(id); return [id, { x: point.x - 24, y: point.y - 24 }];
    }));
    return { positions, edges };
  }, [topology]);
  const highlightedStage = selectedStage ?? (selected === null ? null : graph.get(selected)?.stage_id);
  const nodes: Circle[] = Array.from(graph.values()).map(node => ({
    className: highlightedStage != null && node.stage_id === highlightedStage ? 'stage-highlight' : '',
    id: String(node.id), type: 'circle', position: layout.positions.get(String(node.id))!,
    data: { label: String(node.id), status: node.status, coached: node.origin === "coaching" }, selected: selected === node.id,
  }));
  useEffect(() => {
    setStages([]); setSelectedStage(null);
    setGraph(new Map()); setSelected(null); setError('');
    setStatus(runs.find(run => run.id === runId)?.status ?? 'running');
    if (!runId) return;
    let stopped = false;
    let revision = 0;
    let source = '';
    let timeout: ReturnType<typeof setTimeout>;
    const controller = new AbortController();
    async function poll() {
      let unavailable = false;
      try {
        const response = await fetch(`/api/runs/${encodeURIComponent(runId)}/graph?since=${revision}`, { signal: controller.signal });
        unavailable = response.status === 404 || response.status === 409;
        if (unavailable) {
          const problem = await response.json().catch(() => null);
          if (stopped) return;
          setError(problem?.detail ?? 'Run indisponible');
          if (response.status === 404) {
            try {
              const catalog = await fetch('/api/runs', { signal: controller.signal });
              if (!catalog.ok) throw new Error();
              const values: Run[] = await catalog.json();
              if (!stopped) { setRuns(values); setCatalogError(''); }
            } catch { if (!stopped) setCatalogError('Impossible d’actualiser les runs'); }
          }
          return;
        }
        if (!response.ok) { const problem = await response.json(); throw new Error(problem.detail ?? 'Run indisponible'); }
        const update: GraphUpdate = await response.json();
        if (stopped) return;
        if (update.stages) setStages(update.stages);
        const reset = update.source !== source;
        source = update.source;
        if (reset || update.nodes.length) setGraph(previous => {
          const next = reset ? new Map<number, GraphNode>() : new Map(previous);
          for (const node of update.nodes) next.set(node.id, node);
          return next;
        });
        revision = update.revision;
        setStatus(update.status); setError('');
        if (update.source === 'disk') return;
      } catch (error) { if (!stopped) setError(String(error)); }
      if (!stopped && !unavailable) timeout = setTimeout(poll, 500);
    }
    void poll();
    return () => { stopped = true; controller.abort(); clearTimeout(timeout); };
  }, [runId, runGeneration, refreshRevision]);
  const activeNode = selected === null ? undefined : graph.get(selected);
  const activeSubmission = activeNode ? submissions.get(`${runId}:${activeNode.id}`) : undefined;
  const alternativeId = activeSubmission ? Array.from(graph.values())
    .find(node => node.coaching_command_id === activeSubmission.command.command_id)?.id : undefined;
  return <div className={`app ${coachConfirmed ? 'coach-mode' : ''}`}>
    <header className="toolbar"><div className="brand">MAGMA <span>GEN / {coachConfirmed ? 'COACH' : 'VIEWER'}</span></div>
      <div className="run-status" title={runs.find(run => run.id === runId)?.reason}><i className={status === 'running' ? 'live' : ''} />{status === 'running' ? 'Génération en cours' : status === 'interrupted' ? 'Génération interrompue' : status === 'unsupported' ? 'Format non pris en charge' : status === 'incomplete' ? 'Sauvegarde incomplète' : 'Génération terminée'}<span>{graph.size} nœuds</span></div>
      <button className="coach-toggle" aria-pressed={coachConfirmed} disabled={modePending || (!coachConfirmed && !!coachUnavailable)}
        title={coachUnavailable || 'Les quotas de continuation restent inchangés'} onClick={() => void toggleCoach()}>
        {modePending ? 'Confirmation…' : coachConfirmed ? 'Revenir au Viewer' : 'Passer en Coach'}
      </button>
      <button onClick={() => flow.current?.fitView({ padding: 0.15, duration: 250 })}>Recentrer</button>
    </header>
    <div className="run-picker">
      <input disabled={coachLocked} aria-label="Filtrer les runs" placeholder="Scénario ou définition…" value={filter} onChange={event => setFilter(event.target.value)} />
      <select disabled={coachLocked} aria-label="Run" value={runId} onChange={event => setRunId(event.target.value)}>
        {!runs.length && <option value="">Aucun run</option>}
        {runs.filter(run => run.id === runId || `${run.scenario} ${run.target} ${run.name}`.toLowerCase().includes(filter.toLowerCase())).map(run => <option key={run.id} value={run.id}>{run.scenario} / {run.target} — {run.name} ({run.status})</option>)}
      </select><button disabled={coachLocked} onClick={() => void refresh()}>Actualiser</button>
    </div>
    {controlError && <div className="connection" role="alert">{controlError}</div>}
    {!coachConfirmed && coachUnavailable && <div className="notice">{coachUnavailable}</div>}
    {catalogError && <div className="connection">{catalogError}</div>}
    {error && <div className="connection" role="status">{error}</div>}
    <main><div className="canvas">
    {stages.length > 0 && <nav className="stage-bar" aria-label="Stages">
      {stages.map((stage, index) => <button key={index} aria-pressed={highlightedStage === index}
        aria-label={`Stage ${index + 1} · ${stageLabel(stage)}`} title={`Stage ${index + 1} · ${stageLabel(stage)} — ${stage.goal_description ?? ""}`} onClick={() => { setSelected(null); setSelectedStage(index); }}>
        {index + 1}
      </button>)}
    </nav>}

      <ReactFlow<Circle> nodes={nodes} edges={layout.edges} nodeTypes={nodeTypes}
        onInit={instance => { flow.current = instance; }}
        onNodeClick={(_, node) => { setSelectedStage(null); setSelected(Number(node.id)); }} onPaneClick={() => setSelected(null)}
        nodesDraggable={false} nodesConnectable={false} deleteKeyCode={null} minZoom={0.1} maxZoom={2.5}>
        <Controls showInteractive={false} />
      </ReactFlow>
      {graph.size === 0 && <div className="empty"><div className="empty-circle">…</div><h2>En attente de la première décision</h2><p>L’arbre apparaîtra à mesure que les réponses arrivent.</p></div>}
      <div className="legend"><span><i className="ongoing" />En cours</span><span><i className="finished" />Fini</span><span><i className="optimal" />Fin de stage</span><span><i className="suboptimal" />Sous-optimal</span><span><i className="error" />Échec</span><span><i className="unassessed" />Non évalué</span></div>
    </div>{selectedStage !== null && stages[selectedStage] && <StagePanel stage={stages[selectedStage]} index={selectedStage} onClose={() => setSelectedStage(null)} />}{activeNode && <NodePanel stage={activeNode.stage_id == null ? undefined : stages[activeNode.stage_id]} key={`${runId}:${activeNode.id}`} runId={runId} node={activeNode} coachMode={coachConfirmed && runId === coachRunId} sessionId={sessionId} submission={activeSubmission} alternativeId={alternativeId} onSubmit={command => void submitIntervention(command)} onClose={() => setSelected(null)} />}</main>
  </div>;
}
createRoot(document.getElementById('root')!).render(<App />);
