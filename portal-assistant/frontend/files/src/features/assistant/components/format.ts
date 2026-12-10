import type { Party } from "@/features/assistant/types";

const rupees = new Intl.NumberFormat("en-IN", { style: "currency", currency: "INR", maximumFractionDigits: 0 });

export const formatRupees = (amount: number): string => rupees.format(amount);

const asDate = (iso: string): Date => new Date(`${iso}T00:00:00`);

export const formatDay = (iso: string): string =>
  asDate(iso).toLocaleDateString("en-IN", { weekday: "short", day: "numeric", month: "short" });

export const weekday = (iso: string): string => asDate(iso).toLocaleDateString("en-IN", { weekday: "short" });

export const dayOfMonth = (iso: string): string =>
  asDate(iso).toLocaleDateString("en-IN", { day: "numeric", month: "short" });

export const routeArrow = (route: string): string => route.replace("-", " → ");

export const refundText = (refundable: "yes" | "no" | "not stated"): string =>
  refundable === "yes" ? "Refundable" : refundable === "no" ? "Non-refundable" : "Refund not stated";

/** The portal's own search results page for a route and date, in the link format it reads. */
export const searchLink = (route: string, date: string, party?: Party): string => {
  const [from, to] = route.split("-");
  const params = new URLSearchParams({
    from,
    to,
    trip: "One Way",
    depart: date,
    class: "Economy",
    adults: String(party?.adults ?? 1),
  });
  if (party?.children) params.set("children", String(party.children));
  if (party?.infants) params.set("infants", String(party.infants));
  return `/app/search/results?${params.toString()}`;
};
