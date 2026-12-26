import { useState, useMemo, useCallback } from "react";
import { useAccountChoice } from "../hooks/useDayTraderAccounts";
import { useTrades } from "../hooks/useTrades";
import { AccountSwitch } from "../components/AccountSwitch";
import { TradesTable } from "../components/TradesTable";
import { ErrorState } from "../components/ErrorState";
import { FillQuality } from "../components/FillQuality";

const PAGE_SIZE = 25;

export default function Trades() {
  const { accounts, shown, account, ready, choose } = useAccountChoice();
  const [page, setPage] = useState(0);
  const [symbol, setSymbol] = useState("");
  const [side, setSide] = useState("");

  const filters = useMemo(
    () => ({
      account,
      limit: PAGE_SIZE,
      offset: page * PAGE_SIZE,
      symbol: symbol || undefined,
      side: side || undefined,
    }),
    [account, page, symbol, side],
  );

  const { data: trades, isLoading, isError, error, refetch } = useTrades(filters, ready);
  const { data: allTrades } = useTrades({ limit: 500, account }, ready);

  const symbols = useMemo(() => {
    if (!allTrades) return [];
    return [...new Set(allTrades.map((t) => t.symbol))].filter(Boolean).sort();
  }, [allTrades]);

  const exportCsv = useCallback(() => {
    if (!allTrades?.length) return;
    const headers = [
      "timestamp",
      "symbol",
      "side",
      "quantity",
      "price",
      "filled_price",
      "exit_price",
      "exit_reason",
      "status",
      "llm_reasoning",
    ];
    const cell = (v: unknown) => {
      const s = v == null ? "" : String(v);
      // Quote if the value contains a comma, quote, or newline (llm_reasoning
      // can span lines); double up embedded quotes per RFC 4180.
      return /[",\n\r]/.test(s) ? `"${s.replace(/"/g, '""')}"` : s;
    };
    const rows = allTrades.map((t) =>
      [
        t.timestamp,
        t.symbol,
        t.side,
        t.quantity,
        t.price,
        t.filled_price ?? "",
        t.exit_price ?? "",
        t.exit_reason ?? "",
        t.status,
        t.llm_reasoning,
      ]
        .map(cell)
        .join(","),
    );
    const csv = [headers.join(","), ...rows].join("\n");
    const blob = new Blob([csv], { type: "text/csv" });
    const url = URL.createObjectURL(blob);
    const a = document.createElement("a");
    a.href = url;
    a.download = `trades-${account ? `${account}-` : ""}${new Date().toISOString().slice(0, 10)}.csv`;
    a.click();
    URL.revokeObjectURL(url);
  }, [account, allTrades]);

  return (
    <div className="space-y-6 p-4 sm:p-6">
      <div className="flex items-start justify-between gap-3">
        <div>
          <h1 className="text-2xl font-bold text-white">Day-trader trades</h1>
          <p className="mt-1 text-xs text-muted">
            The intraday day-trader's orders. The core portfolio's orders are on the Core page.
          </p>
        </div>
        <button
          onClick={exportCsv}
          className="rounded-lg border border-border bg-surface px-3 py-1.5 text-xs font-medium text-muted hover:text-white hover:bg-surface-hover transition-colors"
        >
          Export CSV
        </button>
      </div>

      <AccountSwitch
        accounts={accounts}
        shown={shown}
        onChoose={(a) => {
          choose(a);
          setSymbol("");
          setPage(0);
        }}
      />

      {/* Execution quality — latency + slippage over recent orders */}
      <FillQuality account={account} enabled={ready} />

      {/* Filters */}
      <div className="flex flex-wrap gap-3">
        <select
          value={symbol}
          onChange={(e) => {
            setSymbol(e.target.value);
            setPage(0);
          }}
          className="rounded-lg border border-border bg-surface px-3 py-1.5 text-sm text-gray-200 outline-none focus:border-accent"
        >
          <option value="">All Symbols</option>
          {symbols.map((s) => (
            <option key={s} value={s}>
              {s}
            </option>
          ))}
        </select>
        <select
          value={side}
          onChange={(e) => {
            setSide(e.target.value);
            setPage(0);
          }}
          className="rounded-lg border border-border bg-surface px-3 py-1.5 text-sm text-gray-200 outline-none focus:border-accent"
        >
          <option value="">All Sides</option>
          <option value="buy">Buy</option>
          <option value="sell">Sell</option>
        </select>
      </div>

      {/* Table */}
      <div className="rounded-xl border border-border bg-surface p-4">
        {isError ? (
          <ErrorState compact error={error} onRetry={refetch} />
        ) : isLoading || !ready ? (
          <p className="py-8 text-center text-sm text-muted">Loading…</p>
        ) : (
          <TradesTable trades={trades ?? []} showReasoning />
        )}
      </div>

      {/* Pagination */}
      <div className="flex items-center justify-between text-sm text-muted">
        <button
          disabled={page === 0}
          onClick={() => setPage((p) => p - 1)}
          className="rounded-lg border border-border px-3 py-1.5 hover:bg-surface-hover disabled:opacity-30 transition-colors"
        >
          Previous
        </button>
        <span>Page {page + 1}</span>
        <button
          disabled={!trades || trades.length < PAGE_SIZE}
          onClick={() => setPage((p) => p + 1)}
          className="rounded-lg border border-border px-3 py-1.5 hover:bg-surface-hover disabled:opacity-30 transition-colors"
        >
          Next
        </button>
      </div>
    </div>
  );
}
