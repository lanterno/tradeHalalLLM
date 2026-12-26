import { apiFetch } from "./client";
import type { AnalyticsStats, DailyPnl } from "./types";

/** The query of one of the day trader's accounts; the configured one when absent. */
const of = (account?: string) => (account ? `&account=${account}` : "");

export async function fetchAnalytics(days = 7, account?: string): Promise<AnalyticsStats> {
  return apiFetch<AnalyticsStats>(`/api/analytics?days=${days}${of(account)}`);
}

export async function fetchDailyPnl(days = 30, account?: string): Promise<DailyPnl[]> {
  return apiFetch<DailyPnl[]>(`/api/pnl/daily?days=${days}${of(account)}`);
}
