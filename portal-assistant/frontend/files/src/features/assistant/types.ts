/**
 * The fare assistant's wire types: `POST /assistant-api/chat` streams one JSON event per line
 * (gt-agentic-travel-search, prv.api.server). Cards are the tools' own results; the reply text has
 * been checked against them before it is sent. Supplier names arrive already masked ("Option A")
 * for users without `supplier.view`.
 */

export interface FareOffer {
  flight: string;
  airline: string;
  date: string;
  departs: string | null;
  price_per_person: number;
  price_total: number;
  baggage: string;
  refundable: "yes" | "no" | "not stated";
  cabin: string | null;
  fare_family: string | null;
  supplier: string;
  source: string | null;
}

export interface Party {
  adults: number;
  children: number;
  infants: number;
}

export interface FaresData {
  route: string;
  date: string;
  party?: Party;
  searched: string[];
  offers: FareOffer[];
  cheapest: FareOffer | null;
  found: number;
  left_out: number;
  note?: string;
}

export interface SameFlightGroup {
  flight: string;
  departs: string | null;
  cabin: string | null;
  saving: number;
  sellers: { supplier: string; price_per_person: number; cheapest: boolean }[];
}

export interface ComparisonData {
  route: string;
  date: string;
  party?: Party;
  by_airline: FareOffer[];
  same_flight: SameFlightGroup[];
}

export interface CalendarDay {
  date: string;
  price_per_person: number | null;
  source: string | null;
  low: number | null;
  high: number | null;
}

export interface CalendarData {
  route: string;
  days: CalendarDay[];
  cheapest_real_date: string | null;
  note?: string;
}

export interface RulesData {
  passages: { id: string; title: string; airlines: string[]; text: string }[];
}

export type AssistantCard =
  | { type: "fares"; data: FaresData }
  | { type: "comparison"; data: ComparisonData }
  | { type: "calendar"; data: CalendarData }
  | { type: "rules"; data: RulesData };

export type ChatEvent =
  | { type: "status"; text: string }
  | { type: "card"; card: AssistantCard }
  | { type: "text"; text: string }
  | { type: "done"; mode: "llm" | "offline"; verified: string; suggestions: string[] }
  | { type: "error"; text: string };

export type ChatMessage =
  | { id: number; role: "user"; text: string }
  | {
      id: number;
      role: "assistant";
      /** What the agent is doing right now; null once it has answered. */
      status: string | null;
      cards: AssistantCard[];
      text: string | null;
      error: string | null;
    };
