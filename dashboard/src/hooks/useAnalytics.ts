import { useQuery } from "@tanstack/react-query";
import { fetchAnalytics, fetchDailyPnl } from "../api/analytics";

export function useAnalytics(days = 7, account?: string, enabled = true) {
  return useQuery({
    queryKey: ["analytics", days, account],
    queryFn: () => fetchAnalytics(days, account),
    refetchInterval: 30_000,
    enabled,
  });
}

export function useDailyPnl(days = 30, account?: string, enabled = true) {
  return useQuery({
    queryKey: ["dailyPnl", days, account],
    queryFn: () => fetchDailyPnl(days, account),
    refetchInterval: 60_000,
    enabled,
  });
}
