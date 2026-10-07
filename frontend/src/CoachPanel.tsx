import { useState } from 'react';
import { StructuredValue } from './Sections';
import type { Command, Decision, InterventionSubmission } from './control';
import type { NodeDetail } from './types';

interface Parameter { description?: string; type?: string }
interface ToolSpec {
  name: string;
  description?: string;
  arguments?: Record<string, Parameter>;
  parameters?: Record<string, Parameter>;
  optional?: string[];
}
interface ToolDraft { id: string; robot: string; name: string; arguments: Record<string, string> }

function toolArguments(tool: ToolSpec): Record<string, Parameter> {
  return tool.arguments ?? tool.parameters ?? {};
}

export default function CoachPanel({ detail, sessionId, submission, alternativeId, onSubmit }: {
  detail: NodeDetail;
  sessionId: string;
  submission?: InterventionSubmission;
  alternativeId?: number;
  onSubmit: (command: Command) => void;
}) {
  const original = detail.output as unknown as Decision | null;
  const availableTools = (detail.input.tools ?? []) as ToolSpec[];
  const attributes = detail.input.attributes as Record<string, unknown> | undefined;
  const robots = Array.isArray(attributes?.known_robots)
    ? attributes.known_robots.filter((name): name is string => typeof name === 'string') : [];
  const [kind, setKind] = useState<'say' | 'tools'>(original?.tool_calls?.length ? 'tools' : 'say');
  const [say, setSay] = useState(original?.say ?? '');
  const [tools, setTools] = useState<ToolDraft[]>(() => original?.tool_calls?.length
    ? original.tool_calls.map(call => ({
      id: crypto.randomUUID(), robot: call.target_robot_name, name: call.name,
      arguments: Object.fromEntries(Object.entries(call.arguments).map(([name, value]) =>
        [name, typeof value === 'string' ? value : JSON.stringify(value)])),
    }))
    : [{ id: crypto.randomUUID(), robot: robots.length === 1 ? robots[0] : '', name: '', arguments: {} }]);
  const [reason, setReason] = useState('');
  const [expected, setExpected] = useState('');
  const [editing, setEditing] = useState(false);
  const [message, setMessage] = useState('');
  const eligible = detail.execution_finished && detail.kind === 'agent'
    && detail.response_status === 'completed' && !!original?.tool_calls?.length;
  const pending = submission?.status === 'sending' || submission?.status === 'accepted';

  function updateTool(id: string, changes: Partial<ToolDraft>) {
    setTools(values => values.map(value => value.id === id ? { ...value, ...changes } : value));
    setMessage('');
  }

  function submit() {
    if (pending || alternativeId !== undefined) return;
    setMessage('');
    try {
      const decision: Decision = { say: kind === 'say' ? say.trim() : '', tool_calls: [] };
      if (!reason.trim() || !expected.trim()) throw new Error('Le diagnostic et la décision attendue sont obligatoires.');
      if (kind === 'say' && !decision.say) throw new Error('Le message ne peut pas être vide.');
      if (kind === 'tools') {
        if (!tools.length) throw new Error('Ajoutez au moins un appel.');
        decision.tool_calls = tools.map(call => {
          if (!robots.includes(call.robot)) throw new Error('Choisissez un robot disponible pour chaque appel.');
          const tool = availableTools.find(option => option.name === call.name);
          if (!tool) throw new Error('Choisissez un outil disponible pour chaque appel.');
          const args: Record<string, unknown> = {};
          for (const [name, specification] of Object.entries(toolArguments(tool))) {
            const raw = call.arguments[name] ?? '';
            if (!raw.trim()) {
              if (tool.optional?.includes(name)) continue;
              throw new Error(`Renseignez ${tool.name}.${name}.`);
            }
            const type = specification.type;
            if (type === 'str' || type === 'string') { args[name] = raw; continue; }
            let value: unknown;
            try { value = JSON.parse(raw); }
            catch { throw new Error(`${tool.name}.${name} : valeur ${type ?? 'JSON'} invalide.`); }
            const valid = type === 'int' || type === 'integer' ? typeof value === 'number' && Number.isInteger(value)
              : type === 'float' || type === 'number' ? typeof value === 'number' && Number.isFinite(value)
              : type === 'bool' || type === 'boolean' ? typeof value === 'boolean'
              : type === 'list' || type === 'array' ? Array.isArray(value)
              : type === 'dict' || type === 'object' ? value !== null && typeof value === 'object' && !Array.isArray(value)
              : true;
            if (!valid) throw new Error(`${tool.name}.${name} : une valeur de type ${type} est attendue.`);
            args[name] = value;
          }
          return { name: tool.name, target_robot_name: call.robot, arguments: args };
        });
      }
      const command: Command = {
        command_id: submission?.retryCommandId ?? crypto.randomUUID(), session_id: sessionId,
        kind: 'intervention', node_id: detail.id, decision, reason: reason.trim(), expected_decision: expected.trim(),
      };
      if (submission?.retryCommandId && JSON.stringify(command) !== JSON.stringify(submission.command)) {
        command.command_id = crypto.randomUUID();
      }
      onSubmit(command);
    } catch (error) { setMessage(error instanceof Error ? error.message : String(error)); }
  }

  return <>
    {alternativeId !== undefined ? <p className="coach-feedback" role="status">Alternative créée : nœud {alternativeId}.</p>
      : pending ? <div className="coach-feedback" role="status" aria-live="polite">
        <span className="coach-spinner" aria-hidden="true" />
        {submission.status === 'sending' ? 'Envoi de la correction…' : 'Correction acceptée, création de l’alternative…'}
      </div>
      : !eligible ? <p className="muted">Une alternative nécessite une décision d’agent avec des appels d’outils dont l’exécution est terminée.</p>
      : !editing ? <button onClick={() => setEditing(true)}>Créer une alternative</button>
      : <form className="coach-form" onSubmit={event => { event.preventDefault(); submit(); }}>
        <fieldset>
          <legend>Nouvelle décision</legend>
          <label>Type<select value={kind} onChange={event => setKind(event.target.value as 'say' | 'tools')}>
            <option value="say">Message (say)</option><option value="tools">Appels d’outils</option>
          </select></label>
          {kind === 'say' ? <label>Message<textarea required value={say} onChange={event => setSay(event.target.value)} /></label>
            : <>{tools.map((call, index) => {
              const tool = availableTools.find(option => option.name === call.name);
              return <div className="tool-draft" key={call.id}>
                <div className="tool-draft-header"><strong>Appel {index + 1}</strong>
                  <button type="button" onClick={() => setTools(values => values.filter(value => value.id !== call.id))}>Retirer</button>
                </div>
                <div className="tool-draft-selectors">
                  <label>Robot<select required value={call.robot} onChange={event => updateTool(call.id, { robot: event.target.value })}>
                    <option value="">Choisir un robot</option>
                    {call.robot && !robots.includes(call.robot) && <option value={call.robot} disabled>{call.robot} (indisponible)</option>}
                    {robots.map(robot => <option key={robot} value={robot}>{robot}</option>)}
                  </select></label>
                  <label>Outil<select required value={call.name} onChange={event => updateTool(call.id, { name: event.target.value, arguments: {} })}>
                    <option value="">Choisir un outil</option>
                    {call.name && !tool && <option value={call.name} disabled>{call.name} (indisponible)</option>}
                    {availableTools.map(option => <option key={option.name} value={option.name}>{option.name}</option>)}
                  </select></label>
                </div>
                {tool?.description && <p className="tool-description">{tool.description}</p>}
                {tool && Object.entries(toolArguments(tool)).map(([name, specification]) => {
                  const value = call.arguments[name] ?? '';
                  const required = !tool.optional?.includes(name);
                  const type = specification.type;
                  const numeric = ['int', 'integer', 'float', 'number'].includes(type ?? '');
                  const boolean = type === 'bool' || type === 'boolean';
                  const structured = ['list', 'array', 'dict', 'object'].includes(type ?? '');
                  const change = (value: string) => updateTool(call.id, { arguments: { ...call.arguments, [name]: value } });
                  return <label key={name}><span>{name} <small>{type}{required ? '' : ' · facultatif'}</small></span>
                    {specification.description && <small className="argument-description">{specification.description}</small>}
                    {boolean ? <select required={required} value={value} onChange={event => change(event.target.value)}>
                      <option value="">Choisir une valeur</option><option value="true">Vrai</option><option value="false">Faux</option>
                    </select> : structured ? <textarea className="argument-structured" required={required} value={value}
                      placeholder={type === 'list' || type === 'array' ? '[…]' : '{…}'} onChange={event => change(event.target.value)} />
                      : <input required={required} type={numeric ? 'number' : 'text'} step={type === 'int' || type === 'integer' ? 1 : 'any'}
                        value={value} onChange={event => change(event.target.value)} />}
                  </label>;
                })}
                {tool && !Object.keys(toolArguments(tool)).length && <p className="muted">Cet outil ne nécessite aucun argument.</p>}
              </div>;
            })}<button type="button" onClick={() => setTools(values => [...values, {
              id: crypto.randomUUID(), robot: robots.length === 1 ? robots[0] : '', name: '', arguments: {},
            }])}>Ajouter un appel</button></>}
          <label>Raison du diagnostic<textarea required value={reason} onChange={event => setReason(event.target.value)} /></label>
          <label>Décision attendue<textarea required value={expected} onChange={event => setExpected(event.target.value)} /></label>
          <button type="submit">Réinjecter la correction</button>
        </fieldset>
      </form>}
    {alternativeId === undefined && (message || submission?.status === 'failed') && <p role="alert" className="notice">{message || submission?.message}</p>}
    <section className="section"><h3>Instruction</h3><StructuredValue value={detail.input.instruction} /></section>
    <section className="section"><h3>Output</h3><StructuredValue value={detail.output} /></section>
    <section className="section"><h3>Attributs</h3><StructuredValue value={detail.input.attributes} /></section>
    <details className="section"><summary>Outils disponibles</summary><StructuredValue value={detail.input.tools} /></details>
    <section className="section"><h3>Résultat d’exécution</h3><StructuredValue value={detail.execution} /></section>
  </>;
}
