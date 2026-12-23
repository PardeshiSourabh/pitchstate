export type How = { status: "measured" | "estimated" | "unknown"; confidence: number };
export type Player = {
  id: string; team: "home" | "away"; shirt: number | null; goalkeeper: boolean; x: number; y: number; speed: number; heading: number | null; acceleration: number;
  position: How; identity: How; facing: number | null; facing_known: How;
  pressure: { by: string | null; seconds: number | null; side: string | null; opponents_within_1_5s: number; side_known: How };
  next_play: Record<string, number> | null; next_receiver: Record<string, number> | null; quick: number | null; box: number[] | null;
};
export type Ball = { x: number | null; y: number | null; height: number | null; speed: number | null; in_air: number | null; known: How; controlled_by: string | null; pixel: number[] | null };
export type Option = { to: string; length: number; lane_open: number; space: number; way: string; in_view: boolean };
export type MatchEvent = { kind: string; tick: number; player: string | null; team: "home" | "away" | null; confidence: number; to: string | null; complete: boolean | null; long: boolean | null; high: boolean | null; header: boolean | null; one_touch: boolean | null; way: string | null; length: number | null };
export type State = { tick: number; gap: boolean; ball: Ball; players: Player[]; options: Option[]; events: MatchEvent[]; delay: number | null };
export type MatchInfo = { id: string; title: string; strip: [number, number, number, number]; lineup: { name: string; team: number; gk: boolean; shirt: number }[] };
export const API = process.env.NEXT_PUBLIC_API ?? "http://127.0.0.1:8100";
export const PLAYS: [string, string][] = [
  ["simple", "Pass sideways or back"], ["forward", "Pass forward"], ["through", "Through ball"], ["long", "Long ball"],
  ["keep", "Keep it or dribble"], ["finish", "Shot or cross"], ["lose", "Lose it"],
];
export const who = (id: string | null) => (id ? `${id.startsWith("home") ? "Home" : "Away"} ${id.split("-")[1]}` : "Nobody");
export const clock = (tick: number) => `${Math.floor(tick / 600)}:${String(Math.floor((tick % 600) / 10)).padStart(2, "0")}`;
export const pct = (v: number) => `${Math.round(v * 100)}%`;
export function sentence(e: MatchEvent): string {
  const p = who(e.player);
  if (e.kind === "pass") {
    const how = [e.one_touch ? "one-touch" : "", e.header ? "headed" : "", e.high ? "high" : "", e.long ? "long" : ""].filter(Boolean).slice(0, 2).join(", ");
    const way = e.way === "back" ? "back" : e.way ?? "";
    return e.complete ? `${p} played a ${how ? how + " " : ""}pass ${way} to ${who(e.to)}` : `${p}'s ${how ? how + " " : ""}pass ${way} did not reach a teammate`;
  }
  if (e.kind === "dribble") return `${p} carried the ball ${Math.round(e.length ?? 0)} m`;
  if (e.kind === "shot") return `${p} shot`;
  if (e.kind === "tackle") return `${p} won the ball in a challenge`;
  if (e.kind === "loss") return `${p} lost the ball`;
  return "The ball went out of play";
}
