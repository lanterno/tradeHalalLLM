import { apiFetch } from "./client";
import type { HomeStatus, MarketBoard } from "./types";

export async function fetchHome(): Promise<HomeStatus> {
  return apiFetch<HomeStatus>("/api/home");
}

export async function fetchMarketBoard(): Promise<MarketBoard> {
  return apiFetch<MarketBoard>("/api/market/board");
}
