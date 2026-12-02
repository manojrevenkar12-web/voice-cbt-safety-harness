import { ErrorState, EmptyState, Skeleton } from "./components/States";
import { JudgeAndGate } from "./features/judge/JudgeAndGate";
import { Outcomes } from "./features/outcomes/Outcomes";
import { RedTeam } from "./features/redteam/RedTeam";
import { Scheduling } from "./features/schedule/Scheduling";
import { RiskScreen } from "./features/screen/RiskScreen";
import { TurnBudget } from "./features/turn/TurnBudget";
import { useSnapshot } from "./lib/useSnapshot";

export function App() {
  const load = useSnapshot();
  if (load.state === "loading") {
    return (
      <main className="page">
        <Skeleton lines={2} />
        <Skeleton tall />
        <Skeleton lines={4} />
      </main>
    );
  }
  if (load.state === "error") {
    return <main className="page"><ErrorState message={load.message} onRetry={load.retry} /></main>;
  }
  const d = load.data;
  if (!d.table.length) {
    return (
      <main className="page">
        <EmptyState title="No results yet">Run <code>vcs heldout</code> (or <code>vcs dev</code>), then <code>vcs snapshot</code>.</EmptyState>
      </main>
    );
  }
  return (
    <main className="page">
      <TurnBudget data={d} />
      <RiskScreen data={d} />
      <Outcomes data={d} />
      <JudgeAndGate data={d} />
      <Scheduling data={d} />
      <RedTeam data={d} />
      <footer className="section" style={{ color: "var(--ink-soft)", fontSize: "var(--step--1)" }}>
        <p>
          Every number comes from <code>reports/{d.source}.json</code> ({d.source === "heldout" ? "held-out seeds, run once" : "dev seeds"}), generated {d.generated}. The patients,
          their words and the model errors are simulated; see the README for what that means.
        </p>
      </footer>
    </main>
  );
}
