import { useQuery } from "@tanstack/react-query";
import { fetchMarketBoard } from "../api/home";

export function useMarketBoard() {
  return useQuery({
    queryKey: ["market-board"],
    queryFn: fetchMarketBoard,
    // The bars are 16 minutes late and the server keeps one answer for 5 minutes.
    refetchInterval: 300_000,
  });
}
