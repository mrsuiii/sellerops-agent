import { useMutation, useQuery } from "@tanstack/react-query";
import { api } from "../lib/api";

// The buyer help assistant: public, no seller header (anonymous). Each question is independent.

export type HelpSource = { doc_id: string; title: string; excerpt: string };
export type HelpHit = { doc_id: string; section: string; text: string };
export type HelpSearch = { query: string; hits: HelpHit[] };
export type HelpAnswer = {
  mode: "live" | "fake";
  outcome: "answer" | "no_answer" | "none";
  text: string | null;
  reason: string | null;
  sources: HelpSource[];
  searches: HelpSearch[];
  bad_sources: string[];
  stop_reason: string | null;
};

export function useHelpTopics() {
  return useQuery({
    queryKey: ["help", "documents"],
    queryFn: async () => (await api<{ documents: { id: string; title: string }[] }>("/api/help/documents")).documents,
    staleTime: Infinity,
  });
}

export function useAskHelp() {
  return useMutation({
    mutationFn: (question: string) =>
      api<HelpAnswer>("/api/help/ask", { method: "POST", body: { question }, anonymous: true }),
  });
}
