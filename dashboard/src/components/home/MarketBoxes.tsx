import { useState } from "react";
import type { BoardLine, MarketBoard } from "../../api/types";
import { useMarketBoard } from "../../hooks/useMarketBoard";
import { cn, formatPct, formatUsd, parseDay } from "../../lib/utils";

// The two boxes under the market clock: the halal stocks that moved most in the
// latest session, and the ones that traded the most dollars. Only names the
// newest screen holds halal; the market's raw movers are warrants and penny stocks.

const COMPACT = new Intl.NumberFormat("en-US", { notation: "compact", maximumFractionDigits: 1 });

function hue(symbol: string): number {
  let h = 0;
  for (const c of symbol) h = (h * 31 + c.charCodeAt(0)) % 360;
  return h;
}

function Ticker({ symbol }: { symbol: string }) {
  const h = hue(symbol);
  return (
    <div
      className={cn(
        "grid h-9 w-9 shrink-0 place-items-center rounded-lg font-bold text-white",
        symbol.length > 4 ? "text-[8.5px]" : "text-[10px]",
      )}
      style={{ background: `hsl(${h} 38% 26%)`, boxShadow: `inset 0 0 0 1px hsl(${h} 45% 40% / .6)` }}
    >
      {symbol}
    </div>
  );
}

/** The last 20 sessions in grey, the day itself in green or red. */
function Spark({ closes, up }: { closes: number[]; up: boolean }) {
  if (closes.length < 2) return <div />;
  const w = 200, h = 34;
  const lo = Math.min(...closes), span = Math.max(...closes) - lo || 1;
  const pts = closes.map((c, i) => [(i * (w - 6)) / (closes.length - 1) + 1, h - 3 - ((c - lo) / span) * (h - 6)]);
  const d = pts.map(([x, y], i) => `${i ? "L" : "M"}${x.toFixed(1)} ${y.toFixed(1)}`).join(" ");
  const [[px, py], [lx, ly]] = pts.slice(-2);
  return (
    <svg className="hidden h-[34px] w-full sm:block" viewBox={`0 0 ${w} ${h}`} preserveAspectRatio="none" aria-hidden>
      <path d={d} fill="none" stroke="#3f3f5a" strokeWidth={1.4} vectorEffect="non-scaling-stroke" />
      <path
        d={`M${px} ${py} L${lx} ${ly}`}
        stroke={up ? "#4ade80" : "#f87171"}
        strokeWidth={2.4}
        vectorEffect="non-scaling-stroke"
      />
    </svg>
  );
}

function Name({ line }: { line: BoardLine }) {
  return (
    <div className="min-w-0">
      <b className="block truncate text-sm font-semibold text-white">{line.name}</b>
      <span className="text-xs text-muted">
        {line.symbol} · {line.sector}
      </span>
    </div>
  );
}

function Change({ value, pill }: { value: number; pill?: boolean }) {
  return (
    <span
      className={cn(
        "justify-self-end text-right text-[13px] font-semibold tabular-nums",
        value >= 0 ? "text-accent" : "text-loss",
        pill && "min-w-[4.5rem] rounded-md px-2 py-0.5",
        pill && (value >= 0 ? "bg-accent/10" : "bg-loss/10"),
      )}
    >
      {formatPct(value, 2, { signed: true })}
    </span>
  );
}

function sessionLabel(board: MarketBoard): string {
  if (!board.session) return "";
  if (!board.complete) return "today so far, 16 minutes late";
  return parseDay(board.session).toLocaleDateString("en-GB", { weekday: "long", day: "numeric", month: "short" });
}

function Movers({ board }: { board: MarketBoard }) {
  const [dir, setDir] = useState<"rising" | "falling">("rising");
  const lines = (dir === "rising" ? board.rising : board.falling) ?? [];
  return (
    <section className="rounded-xl border border-border bg-surface p-4">
      <header className="mb-2 flex flex-wrap items-start gap-3">
        <div>
          <h2 className="text-base font-semibold text-white">Biggest moves</h2>
          <p className="text-xs text-muted">
            Halal stocks only · {board.screened} screened · {sessionLabel(board)}
          </p>
        </div>
        <div className="ml-auto flex rounded-lg border border-border bg-bg p-0.5 text-[12.5px]" role="group">
          {(["rising", "falling"] as const).map((d) => (
            <button
              key={d}
              type="button"
              aria-pressed={dir === d}
              onClick={() => setDir(d)}
              className={cn(
                "rounded-md px-3 py-1 font-medium text-muted",
                dir === d && (d === "rising" ? "bg-accent/15 text-accent" : "bg-loss/15 text-loss"),
              )}
            >
              {d === "rising" ? "Rising" : "Falling"}
              <small className="ml-1.5 tabular-nums opacity-70">{d === "rising" ? board.rose : board.fell}</small>
            </button>
          ))}
        </div>
      </header>
      {lines.length === 0 ? (
        <p className="py-6 text-center text-sm text-muted">No halal stock {dir === "rising" ? "rose" : "fell"}.</p>
      ) : (
        <div>
          {lines.map((l, i) => (
            <div
              key={l.symbol}
              className={cn(
                "grid grid-cols-[36px_minmax(0,1fr)_auto_auto] items-center gap-3 rounded-lg px-1 py-2 hover:bg-surface-hover sm:grid-cols-[16px_36px_minmax(0,1.2fr)_minmax(90px,1fr)_auto_auto]",
                i > 0 && "border-t border-border",
              )}
            >
              <span className="hidden text-right text-xs tabular-nums text-muted/70 sm:block">{i + 1}</span>
              <Ticker symbol={l.symbol} />
              <Name line={l} />
              <Spark closes={l.closes} up={l.change >= 0} />
              <span className="text-right text-sm tabular-nums text-white">{formatUsd(l.close)}</span>
              <Change value={l.change} pill />
            </div>
          ))}
        </div>
      )}
      <p className="mt-2 border-t border-border px-1 pt-2 text-[11.5px] text-muted">
        Close to close, from the whole market's bars, 16 minutes late. The small line is the last 20 sessions.
      </p>
    </section>
  );
}

function Traded({ board }: { board: MarketBoard }) {
  const lines = board.traded ?? [];
  const top = Math.max(3.5, ...lines.map((l) => l.vs_usual ?? 0));
  return (
    <section className="rounded-xl border border-border bg-surface p-4">
      <header className="mb-2">
        <h2 className="text-base font-semibold text-white">Most traded</h2>
        <p className="text-xs text-muted">Halal stocks · by dollars traded · {sessionLabel(board)}</p>
      </header>
      <div>
        {lines.map((l, i) => (
          <div
            key={l.symbol}
            className={cn(
              "grid grid-cols-[36px_minmax(0,1fr)_auto_auto] items-center gap-x-3 gap-y-1.5 rounded-lg px-1 py-2 hover:bg-surface-hover sm:grid-cols-[16px_36px_minmax(0,1.2fr)_auto_auto_minmax(140px,1fr)]",
              i > 0 && "border-t border-border",
            )}
          >
            <span className="hidden text-right text-xs tabular-nums text-muted/70 sm:block">{i + 1}</span>
            <Ticker symbol={l.symbol} />
            <Name line={l} />
            <span className="text-right text-sm tabular-nums text-white">{formatUsd(l.close)}</span>
            <Change value={l.change} />
            <div className="col-span-full flex flex-col gap-1 sm:col-span-1">
              <div className="flex justify-between gap-2 text-xs text-muted">
                <span>
                  <b className="font-semibold text-white tabular-nums">${COMPACT.format(l.traded)}</b> traded
                </span>
                {l.vs_usual !== null && (
                  <span className="tabular-nums">
                    {l.vs_usual.toFixed(1)}× {board.complete ? "usual" : "a usual day, so far"}
                  </span>
                )}
              </div>
              {l.vs_usual !== null && (
                <div className="relative h-1.5 rounded bg-border">
                  <i
                    className="absolute inset-y-0 left-0 rounded bg-gradient-to-r from-blue-500/70 to-blue-400"
                    style={{ width: `${Math.min(1, l.vs_usual / top) * 100}%` }}
                  />
                  <u className="absolute -inset-y-1 w-0.5 rounded bg-gray-200" style={{ left: `${(1 / top) * 100}%` }} />
                </div>
              )}
            </div>
          </div>
        ))}
      </div>
      <p className="mt-2 border-t border-border px-1 pt-2 text-[11.5px] text-muted">
        The bar is the day's volume against the stock's usual: its 20-session average, the white tick.
        {board.complete && board.median_vs_usual != null && (
          <> Across all {board.count} halal stocks the middle one traded {board.median_vs_usual.toFixed(1)}× usual.</>
        )}
      </p>
    </section>
  );
}

export function MarketBoxes() {
  const { data, isLoading, isError } = useMarketBoard();
  if (isLoading) {
    return (
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        {[0, 1].map((k) => (
          <div key={k} className="h-[520px] animate-pulse rounded-xl border border-border bg-surface" />
        ))}
      </section>
    );
  }
  if (isError || !data || data.unavailable || !data.session) {
    return (
      <p className="rounded-xl border border-border bg-surface p-4 text-sm text-muted">
        The market boxes are empty: {data?.unavailable ?? "the board could not be read"}.
      </p>
    );
  }
  return (
    <div className="space-y-2">
      {data.late && <p className="px-1 text-sm text-muted">{data.late}</p>}
      <section className="grid grid-cols-1 gap-4 lg:grid-cols-2">
        <Movers board={data} />
        <Traded board={data} />
      </section>
    </div>
  );
}
