export type Data = Record<string, unknown>;
export interface GraphNode {
  id: number;
  origin?: string;
  stage_id?: number | null;
  parent_id: number | null;

  status: string;
  revision: number;
  coaching_command_id?: string | null;
}
export interface NodeDetail extends GraphNode {
  input: Data;
  output: Data | null;
  error: Data | null;
  internal_steps: Array<{
    id?: string;
    component?: string;
    origin?: string;
    full_prompt?: string;
    input_elements?: Data;
    output_raw?: string;
    output_formatted?: Data;
    interaction_id?: string;
    http_status?: number;
    total_input_tokens?: number | null;
    total_cached_tokens?: number | null;
    total_thought_tokens?: number | null;
    retries?: Data[];
    error?: string;
  }>;
  execution_finished: boolean;
  response_status: 'completed' | 'error';
  execution: Data;
  score: Data;
  coaching: Data;
  coaching_source: Data;
  coaching_attempt_ids: number[];
  kind: string;
}
export interface GraphUpdate { source: "live" | "disk"; stages?: Stage[]; revision: number; status: string; nodes: GraphNode[] }
export const statusLabels: Record<string, string> = {
  ongoing: 'En cours', finished: 'Fini', optimal: 'Optimal', suboptimal: 'Sous-optimal',
  error: 'Échec', invalid: 'Réponse invalide', unassessed: 'Non évalué',
};

export interface Stage {
  goal_description?: string;
  stage_name?: string;
  request_type?: string;
  text_only?: boolean;
  text_only_validation?: string;
  allow_tools_before_answer?: boolean;
  target_tool_calls?: number | null;
  max_tool_calls?: number | null;
}
export function stageLabel(stage: Stage): string {
  if (stage.text_only === undefined) return 'Type inconnu';
  if (!stage.text_only) return 'Action';
  return stage.text_only_validation === 'say_only' ? 'Texte · sans juge' : 'Texte · juge';
}

export interface ControlStatus {
  available: boolean;
  accepting: boolean;
  reason: string;
  coach_mode_active: boolean;
  session_id: string | null;
}
