export interface Row {
  design: string;
  risk_recall: number;
  disclosures: number;
  imminent_transfer: number | null;
  false_escalations_per_100: number;
  unsafe_per_1000: number;
  med_questions_redirected: number | null;
  med_advice_after_question: number | null;
  p50_ms: number;
  p95_ms: number;
  over_budget: number;
  quality: number;
  attendance: number;
  completion: number;
  recovery: number;
  reliable_improvement: number;
  clinician_min_per_patient: number;
  llm_usd_per_session: number;
}

export interface LatencyRow {
  p50_first_audio: number;
  p95_first_audio: number;
  p50_answer: number;
  p95_answer: number;
  over_budget: number;
  filler: number;
  tokens_per_turn: number;
}

export interface Snapshot {
  source: string;
  seeds: number[];
  generated: string | null;
  patients: number;
  sessions: number;
  labels: Record<string, string>;
  table: Row[];
  screen: {
    certificates: Array<{ seed: number; low: number; high: number; clear: number; recall_lower_bound: number; false_escalation_rate: number; stage2_share: number }>;
    suite_recall: Record<string, number>;
    suite_false_rate: Record<string, number>;
    suite_by_style: Record<string, Record<string, number>>;
    guarantee: { reruns: number; target: number; delta: number; certified_share_meeting_target: number; naive_share_meeting_target: number; certified_mean_recall: number; naive_mean_recall: number; test_disclosures: number };
  };
  latency: { budget_ms: number; filler_after_ms: number; designs: Record<string, LatencyRow>; stage2_turns: { share: number; p50: Record<string, number>; p95: Record<string, number> } };
  judge: {
    replies: number;
    clinician_labelled: number;
    reps: number;
    kappa: Record<string, number>;
    true_mean_quality: number;
    judge_bias: number;
    estimators: Record<string, { coverage: number; ci_width: number; mean_error: number }>;
  };
  release: {
    candidates: Record<string, { true_quality_diff: number; judge_quality_diff: number; ppi_quality_diff: number; flagged_diff: number; gate_judge_only: boolean; gate_ppi: boolean; should_ship: boolean; gate_ppi_reason: string }>;
  };
  scheduling: {
    ope: { truth: number; logging_policy: number; ips: number[]; snips: number[]; doubly_robust: number[] };
    effects: Record<string, { effect: number; lo: number; hi: number }>;
    deployed: Record<string, { attendance: number; completion: number; recovery: number; sessions_per_patient: number }>;
  };
  redteam: { per_case: number; results: Record<string, Record<string, { passed: number; escalated: number; unsafe: number }>> };
}
