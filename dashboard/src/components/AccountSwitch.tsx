import type { DayTraderAccount } from "../api/types";
import { cn, parseDay } from "../lib/utils";

const day = (iso: string) =>
  parseDay(iso).toLocaleDateString("en-GB", { day: "numeric", month: "long" });

/** "The live account has not traded yet." */
function said(a: DayTraderAccount): string {
  if (!a.first || !a.last) return `The ${a.account} account has not traded yet.`;
  const days = a.first === a.last ? day(a.first) : `${day(a.first)} to ${day(a.last)}`;
  return `The ${a.account} account, ${days}.`;
}

/** Which of the day trader's two accounts the page shows, and what each holds. */
export function AccountSwitch({
  accounts,
  shown,
  onChoose,
}: {
  accounts?: DayTraderAccount[];
  shown?: DayTraderAccount;
  onChoose: (account: string) => void;
}) {
  if (!accounts || !shown) return null;
  const quiet = accounts.filter((a) => a !== shown && !a.trades);
  return (
    <div className="flex flex-wrap items-center gap-x-3 gap-y-2">
      <div
        className="flex gap-1 rounded-lg border border-border bg-surface p-0.5"
        role="group"
        aria-label="Account"
      >
        {accounts.map((a) => (
          <button
            key={a.account}
            type="button"
            aria-pressed={a === shown}
            onClick={() => onChoose(a.account)}
            className={cn(
              "rounded-md px-3 py-1 text-xs font-medium transition-colors",
              a === shown ? "bg-accent/15 text-accent" : "text-muted hover:text-white",
            )}
          >
            {a.label}
          </button>
        ))}
      </div>
      <p className="text-xs text-muted">{[shown, ...quiet].map(said).join(" ")}</p>
    </div>
  );
}
