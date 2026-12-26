import { useState } from "react";
import { useQuery } from "@tanstack/react-query";
import { fetchDayTraderAccounts } from "../api/trades";

export function useDayTraderAccounts() {
  return useQuery({
    queryKey: ["dayTraderAccounts"],
    queryFn: fetchDayTraderAccounts,
    refetchInterval: 60_000,
  });
}

/**
 * The account a page shows: the one chosen, else the configured one if it has
 * trades, else the one that has. `ready` is false until that is known, so the
 * page does not open on one account and jump to the other. If the list cannot be
 * read, `account` stays undefined and the server answers for the configured one.
 */
export function useAccountChoice() {
  const { data: accounts, isPending } = useDayTraderAccounts();
  const [chosen, setChosen] = useState<string>();
  const current = accounts?.find((a) => a.current);
  const opens = current?.trades ? current : (accounts?.find((a) => a.trades) ?? current);
  const shown = accounts?.find((a) => a.account === chosen) ?? opens;
  return { accounts, shown, account: shown?.account, ready: !isPending, choose: setChosen };
}
