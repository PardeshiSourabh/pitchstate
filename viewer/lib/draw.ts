import type { MatchInfo, State } from "./types";
export const INK = "#1c1b19", LINE = "#b9b4a7", GROUND = "#f4f2ec", HOME = "#1f5fbf", AWAY = "#c4570a", CHERRY = "#430107";
const colour = (t: string) => (t === "home" ? HOME : AWAY);
function fit(c: HTMLCanvasElement, w: number, h: number) {
  const d = Math.min(window.devicePixelRatio || 1, 2);
  if (c.width !== Math.round(w * d) || c.height !== Math.round(h * d)) { c.width = Math.round(w * d); c.height = Math.round(h * d); }
  const g = c.getContext("2d")!; g.setTransform(d, 0, 0, d, 0, 0); return g;
}
export function pitchPoint(w: number, x: number, y: number) { const s = w / 111; return [(x + 55.5) * s, (y + 37) * s] as const; }
export function drawPitch(c: HTMLCanvasElement, s: State, chosen: string | null) {
  const w = c.clientWidth, h = (w * 74) / 111, k = w / 111, g = fit(c, w, h), P = (x: number, y: number) => pitchPoint(w, x, y);
  g.fillStyle = GROUND; g.fillRect(0, 0, w, h); g.strokeStyle = LINE; g.lineWidth = 1.2;
  const box = (x: number, y: number, a: number, b: number) => { const [u, v] = P(x, y); g.strokeRect(u, v, a * k, b * k); };
  box(-52.5, -34, 105, 68); box(-52.5, -20.16, 16.5, 40.32); box(36, -20.16, 16.5, 40.32); box(-52.5, -9.16, 5.5, 18.32); box(47, -9.16, 5.5, 18.32); box(-54.5, -3.66, 2, 7.32); box(52.5, -3.66, 2, 7.32);
  g.beginPath(); g.moveTo(...P(0, -34)); g.lineTo(...P(0, 34)); g.stroke(); g.beginPath(); g.arc(...P(0, 0), 9.15 * k, 0, 7); g.stroke();
  const me = s.players.find((p) => p.id === chosen), r = Math.max(5, 1.35 * k);
  if (me && s.ball.controlled_by === me.id)
    for (const o of s.options) {
      const t = s.players.find((p) => p.id === o.to); if (!t) continue;
      g.strokeStyle = colour(me.team); g.globalAlpha = 0.12 + 0.6 * o.lane_open; g.lineWidth = 0.6 + 2.2 * o.lane_open; g.setLineDash(o.lane_open < 0.5 ? [4, 5] : []); g.beginPath(); g.moveTo(...P(me.x, me.y)); g.lineTo(...P(t.x, t.y)); g.stroke();
    }
  g.setLineDash([]); g.globalAlpha = 1;
  if (me?.pressure.by) { const q = s.players.find((p) => p.id === me.pressure.by); if (q && (me.pressure.seconds ?? 9) < 3) { g.strokeStyle = CHERRY; g.lineWidth = 2; g.beginPath(); g.moveTo(...P(q.x, q.y)); g.lineTo(...P(me.x, me.y)); g.stroke(); } }
  for (const p of s.players) {
    const [u, v] = P(p.x, p.y), measured = p.position.status === "measured"; g.globalAlpha = p.position.status === "unknown" ? 0.25 : 1;
    if (p.facing !== null) { const a = (p.facing * Math.PI) / 180; g.fillStyle = colour(p.team); g.globalAlpha *= 0.28; g.beginPath(); g.moveTo(u, v); g.arc(u, v, r * 2.7, a - 0.52, a + 0.52); g.closePath(); g.fill(); g.globalAlpha = 1; }
    g.beginPath(); g.arc(u, v, r, 0, 7); g.fillStyle = measured ? colour(p.team) : GROUND; g.fill(); g.lineWidth = measured ? 1.5 : 2; g.strokeStyle = measured ? GROUND : colour(p.team); g.setLineDash(measured ? [] : [3, 3]); g.stroke(); g.setLineDash([]);
    if (p.id === chosen) { g.strokeStyle = CHERRY; g.lineWidth = 2.5; g.beginPath(); g.arc(u, v, r + 4, 0, 7); g.stroke(); }
    if (r >= 8) { g.fillStyle = measured ? "#fff" : INK; g.font = `600 ${Math.max(12, r)}px system-ui`; g.textAlign = "center"; g.textBaseline = "middle"; g.fillText(String(p.shirt ?? ""), u, v + 0.5); }
    g.globalAlpha = 1;
  }
  const b = s.ball;
  if (b.x !== null && b.y !== null) {
    const [u, v] = P(b.x, b.y), up = Math.min(b.height ?? 0, 12) * k * 0.6;
    if (up > 2) { g.fillStyle = "rgba(28,27,25,.25)"; g.beginPath(); g.ellipse(u, v, 5, 3, 0, 0, 7); g.fill(); }
    g.beginPath(); g.arc(u, v - up, 5, 0, 7); g.fillStyle = b.known.status === "measured" ? INK : GROUND; g.fill(); g.strokeStyle = b.known.status === "measured" ? "#fff" : INK; g.lineWidth = 2; g.stroke();
  }
}
export function drawCamera(c: HTMLCanvasElement, pic: ImageBitmap | null, s: State | null, m: MatchInfo, chosen: string | null) {
  const [x0, y0, x1, y1] = m.strip, wide = x1 - x0, tall = y1 - y0, w = c.clientWidth; let vx = 0, vw = wide;
  if (w < 700) { vw = Math.min(wide, 1500); const p = s?.players.find((q) => q.id === chosen)?.box, at = s?.ball.pixel?.[0] ?? (p ? (p[0] + p[2]) / 2 : wide / 2); vx = Math.max(0, Math.min(wide - vw, at - x0 - vw / 2)); }
  const k = w / vw, g = fit(c, w, tall * k); g.fillStyle = "#26302a"; g.fillRect(0, 0, w, tall * k);
  if (pic) { const q = pic.width / wide; g.drawImage(pic, vx * q, 0, vw * q, pic.height, 0, 0, w, tall * k); }
  if (!s) return;
  if (!pic) { g.fillStyle = "#a9b5ad"; g.font = "14px system-ui"; g.textAlign = "left"; g.textBaseline = "bottom"; g.fillText("Outlines only, without the film.", 12, tall * k - 5); }          // below the near touchline
  for (const p of s.players) if (p.box) { const [a, b, e, f] = p.box; g.strokeStyle = p.id === chosen ? "#fff" : p.team === "home" ? "#7fb0ff" : "#ffa863"; g.lineWidth = p.id === chosen ? 2.5 : 1.2; g.strokeRect((a - x0 - vx) * k, (b - y0) * k, (e - a) * k, (f - b) * k); }
  if (s.ball.pixel) { g.strokeStyle = "#fff"; g.lineWidth = 2; g.beginPath(); g.arc((s.ball.pixel[0] - x0 - vx) * k, (s.ball.pixel[1] - y0) * k, 7, 0, 7); g.stroke(); }
}
