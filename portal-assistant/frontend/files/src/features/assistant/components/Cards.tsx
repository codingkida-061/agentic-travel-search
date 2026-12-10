import { useState, type ReactNode } from "react";
import { ArrowUpRight, ChevronDown } from "lucide-react";
import type {
  AssistantCard,
  CalendarData,
  ComparisonData,
  FareOffer,
  FaresData,
  RulesData,
} from "@/features/assistant/types";
import {
  dayOfMonth,
  formatDay,
  formatRupees,
  refundText,
  routeArrow,
  searchLink,
  weekday,
} from "@/features/assistant/components/format";

/** How many rows a card shows before "Show all": a short list is read, a long one is skimmed. */
const VISIBLE = 3;

interface CardActions {
  /** Ask the agent something on the user's behalf (a tapped calendar day, say). */
  onAsk: (query: string) => void;
  /** Open a portal page (the search results for this route and date). */
  onOpen: (link: string) => void;
}

const Shell = ({ title, meta, children }: { title: string; meta?: string; children: ReactNode }) => (
  <section className="overflow-hidden rounded-2xl border border-cloud-200 bg-cloud-0 shadow-sm">
    <header className="flex items-baseline justify-between gap-3 border-b border-cloud-100 px-3.5 py-2.5">
      <h4 className="text-[13px] font-semibold tracking-tight text-forest-900">{title}</h4>
      {meta && <span className="shrink-0 text-[11px] text-ink-500">{meta}</span>}
    </header>
    {children}
  </section>
);

const Pill = ({ tone, children }: { tone: "lime" | "cloud" | "amber"; children: ReactNode }) => {
  const tones = {
    lime: "bg-lime-100 text-forest-900",
    cloud: "bg-cloud-100 text-ink-600",
    amber: "bg-amber-100 text-amber-900",
  };
  return (
    <span className={`inline-flex items-center rounded-full px-2 py-0.5 text-[10.5px] font-medium ${tones[tone]}`}>
      {children}
    </span>
  );
};

const sourceTone = (source: string | null): "lime" | "cloud" | "amber" =>
  !source ? "cloud" : source.startsWith("Estimate") ? "amber" : source.startsWith("Recorded") ? "cloud" : "lime";

const ShowAll = ({ hidden, onClick }: { hidden: number; onClick: () => void }) => (
  <button
    type="button"
    onClick={onClick}
    className="flex min-h-11 w-full items-center justify-center gap-1 border-t border-cloud-100 text-xs font-medium text-forest-700 hover:bg-cloud-50"
  >
    Show {hidden} more <ChevronDown className="h-3.5 w-3.5" aria-hidden="true" />
  </button>
);

const OfferRow = ({ offer, best }: { offer: FareOffer; best: boolean }) => (
  <li className={`flex items-start justify-between gap-3 px-3.5 py-2.5 ${best ? "bg-lime-100/50" : ""}`}>
    <div className="min-w-0 space-y-0.5">
      <p className="flex flex-wrap items-center gap-x-2 gap-y-1 font-mono text-[13px] font-semibold text-forest-900">
        {offer.flight}
        {offer.departs && <span className="font-normal text-ink-600">{offer.departs}</span>}
        {best && <Pill tone="lime">Cheapest</Pill>}
      </p>
      <p className="text-[11.5px] text-ink-600">
        {offer.baggage === "not stated" ? "Baggage not stated" : offer.baggage} · {refundText(offer.refundable)}
        {offer.cabin ? ` · ${offer.cabin.toLowerCase()}` : ""}
      </p>
      <p className="flex flex-wrap items-center gap-1.5 text-[11px] text-ink-500">
        {offer.supplier}
        {offer.source && <Pill tone={sourceTone(offer.source)}>{offer.source}</Pill>}
      </p>
    </div>
    <p className="shrink-0 text-right font-mono text-[15px] font-semibold text-forest-900">
      {formatRupees(offer.price_per_person)}
      <span className="block font-sans text-[10.5px] font-normal text-ink-500">per person</span>
    </p>
  </li>
);

const PortalSearch = ({ link, onOpen }: { link: string; onOpen: (link: string) => void }) => (
  <button
    type="button"
    onClick={() => onOpen(link)}
    className="flex min-h-11 w-full items-center justify-center gap-1.5 border-t border-cloud-100 bg-cloud-50 text-xs font-semibold text-forest-900 hover:bg-cloud-100"
  >
    Search this in the portal <ArrowUpRight className="h-3.5 w-3.5" aria-hidden="true" />
  </button>
);

const FaresCard = ({ data, onOpen }: { data: FaresData } & CardActions) => {
  const [all, setAll] = useState(false);
  const shown = all ? data.offers : data.offers.slice(0, VISIBLE);
  return (
    <Shell title={routeArrow(data.route)} meta={formatDay(data.date)}>
      {data.offers.length === 0 ? (
        <p className="px-3.5 py-3 text-xs text-ink-600">{data.note ?? "No fares found."}</p>
      ) : (
        <ul className="divide-y divide-cloud-100">
          {shown.map((offer, index) => (
            <OfferRow key={`${offer.flight}-${offer.supplier}-${offer.price_per_person}-${index}`} offer={offer} best={index === 0} />
          ))}
        </ul>
      )}
      {!all && data.offers.length > VISIBLE && (
        <ShowAll hidden={data.offers.length - VISIBLE} onClick={() => setAll(true)} />
      )}
      <PortalSearch link={searchLink(data.route, data.date, data.party)} onOpen={onOpen} />
    </Shell>
  );
};

const ComparisonCard = ({ data, onOpen }: { data: ComparisonData } & CardActions) => (
  <Shell title={`Compare · ${routeArrow(data.route)}`} meta={formatDay(data.date)}>
    {data.same_flight.length > 0 && (
      <div className="space-y-2 px-3.5 py-3">
        {data.same_flight.slice(0, VISIBLE).map((group) => (
          <div key={`${group.flight}-${group.departs}-${group.cabin}`} className="rounded-xl bg-cloud-50 px-3 py-2">
            <p className="flex flex-wrap items-center gap-2 text-[12px] text-ink-600">
              <span className="font-mono font-semibold text-forest-900">{group.flight}</span>
              {group.departs}
              {group.cabin && <span>{group.cabin.toLowerCase()}</span>}
              {group.saving > 0 && <Pill tone="lime">Save {formatRupees(group.saving)}</Pill>}
            </p>
            <ul className="mt-1.5 space-y-1">
              {group.sellers.map((seller) => (
                <li key={seller.supplier} className="flex items-center justify-between text-[12px]">
                  <span className={seller.cheapest ? "font-semibold text-forest-900" : "text-ink-600"}>
                    {seller.supplier}
                  </span>
                  <span className={`font-mono ${seller.cheapest ? "font-semibold text-forest-900" : "text-ink-600"}`}>
                    {formatRupees(seller.price_per_person)}
                  </span>
                </li>
              ))}
            </ul>
          </div>
        ))}
      </div>
    )}
    {data.by_airline.length > 0 ? (
      <ul className="divide-y divide-cloud-100 border-t border-cloud-100">
        {data.by_airline.map((offer, index) => (
          <li key={`${offer.airline}-${offer.flight}`} className="flex items-center justify-between gap-3 px-3.5 py-2 text-[12px]">
            <span className="min-w-0 text-ink-600">
              <span className="font-mono font-semibold text-forest-900">{offer.flight}</span> {offer.departs ?? ""}
            </span>
            <span className={`font-mono ${index === 0 ? "font-semibold text-forest-900" : "text-ink-700"}`}>
              {formatRupees(offer.price_per_person)}
            </span>
          </li>
        ))}
      </ul>
    ) : (
      <p className="px-3.5 py-3 text-xs text-ink-600">No fares to compare for this route and date.</p>
    )}
    <PortalSearch link={searchLink(data.route, data.date, data.party)} onOpen={onOpen} />
  </Shell>
);

const CalendarCard = ({ data, onAsk }: { data: CalendarData } & CardActions) => (
  <Shell title={`Fare calendar · ${routeArrow(data.route)}`}>
    <div className="grid grid-cols-4 gap-1.5 px-3 py-3">
      {data.days.map((day) => {
        const estimate = day.source?.startsWith("Estimate") ?? false;
        const best = day.date === data.cheapest_real_date;
        const empty = day.price_per_person === null;
        return (
          <button
            key={day.date}
            type="button"
            disabled={empty}
            title={day.source ?? "No fare for this day"}
            onClick={() => onAsk(`Fares ${data.route} on ${day.date}`)}
            className={`min-h-[60px] rounded-xl border px-1 py-1.5 text-center transition-colors ${
              best ? "border-forest-700 bg-lime-100" : "border-cloud-200 bg-cloud-0 enabled:hover:bg-cloud-50"
            } ${estimate ? "border-dashed" : ""} disabled:opacity-50`}
          >
            <span className="block text-[10.5px] text-ink-500">
              {weekday(day.date)} {dayOfMonth(day.date)}
            </span>
            <span className={`block font-mono text-[12px] font-semibold ${estimate ? "text-ink-600" : "text-forest-900"}`}>
              {empty ? "—" : formatRupees(day.price_per_person as number)}
            </span>
            {estimate && <span className="block text-[9.5px] font-medium text-amber-900">estimate</span>}
          </button>
        );
      })}
    </div>
    <p className="border-t border-cloud-100 px-3.5 py-2 text-[11px] text-ink-500">
      Solid days are real fares; dashed days are estimates, not bookable. Tap a day to search it.
    </p>
  </Shell>
);

const RulesCard = ({ data }: { data: RulesData }) => {
  const [open, setOpen] = useState<string | null>(null);
  return (
    <Shell title="Fare rules" meta={`${data.passages.length} passages`}>
      <ul className="divide-y divide-cloud-100">
        {data.passages.map((passage) => (
          <li key={passage.id}>
            <button
              type="button"
              aria-expanded={open === passage.id}
              onClick={() => setOpen(open === passage.id ? null : passage.id)}
              className="flex min-h-11 w-full items-center justify-between gap-3 px-3.5 text-left text-[12px] hover:bg-cloud-50"
            >
              <span className="min-w-0 truncate font-medium text-forest-900">
                {passage.airlines.join(", ")} · {passage.title || "Rule"}
              </span>
              <ChevronDown
                className={`h-3.5 w-3.5 shrink-0 text-ink-500 transition-transform ${open === passage.id ? "rotate-180" : ""}`}
                aria-hidden="true"
              />
            </button>
            {open === passage.id && (
              <pre className="max-h-48 overflow-auto whitespace-pre-wrap bg-cloud-50 px-3.5 py-2 font-mono text-[11px] leading-relaxed text-ink-700">
                {passage.text}
              </pre>
            )}
          </li>
        ))}
      </ul>
    </Shell>
  );
};

const CardView = ({ card, ...actions }: { card: AssistantCard } & CardActions) => {
  if (card.type === "fares") return <FaresCard data={card.data} {...actions} />;
  if (card.type === "comparison") return <ComparisonCard data={card.data} {...actions} />;
  if (card.type === "calendar") return <CalendarCard data={card.data} {...actions} />;
  return <RulesCard data={card.data} />;
};

export default CardView;
