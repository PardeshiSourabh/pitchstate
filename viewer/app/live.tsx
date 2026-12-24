"use client";
import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import { API, PLAYS, clock, pct, sentence, who, type How, type MatchEvent, type MatchInfo, type State } from "@/lib/types";
import { drawCamera, drawPitch, pitchPoint } from "@/lib/draw";

const how = (h: How) => (h.status === "unknown" ? "Not known" : `${h.status === "measured" ? "Seen in the picture" : "Worked out"}, ${pct(h.confidence)} sure`);
const compass = (deg: number) => (Math.abs(deg) <= 45 ? "right" : Math.abs(deg) >= 135 ? "left" : deg > 0 ? "towards the camera" : "away from the camera");

export function Live({ wanted }: { wanted: string | null }) {
  const [info, setInfo] = useState<MatchInfo | null>(null), [state, setState] = useState<State | null>(null), [pick, setPick] = useState<string | null>(null), [log, setLog] = useState<MatchEvent[]>([]), [note, setNote] = useState("Connecting to the live feed."), [table, setTable] = useState(false);
  const pitch = useRef<HTMLCanvasElement>(null), camera = useRef<HTMLCanvasElement>(null), pics = useRef(new Map<number, ImageBitmap>()), last = useRef<string | null>(null);
  useEffect(() => {
    let stop = false;
    (async () => {
      while (!stop) {
        try { const all = await (await fetch(`${API}/api/matches`)).json(); const id = wanted ?? all[0]?.id; if (id) { const r = await fetch(`${API}/api/matches/${id}`); if (r.ok) { setInfo(await r.json()); return; } setNote("No match with that name."); return; } setNote("No match has been set up yet."); }
        catch { setNote("The live feed is not answering. Trying again."); }
        await new Promise((r) => setTimeout(r, 2000));
      }
    })();
    return () => { stop = true; };
  }, [wanted]);
  useEffect(() => {
    if (!info) return;
    let a: WebSocket, b: WebSocket, dead = false, retry: ReturnType<typeof setTimeout>;
    const base = `${API.replace(/^http/, "ws")}/api/matches/${info.id}`;
    const open = () => {
      a = new WebSocket(`${base}/live`); b = new WebSocket(`${base}/picture`); b.binaryType = "arraybuffer";
      a.onmessage = (e) => { const s = JSON.parse(e.data); if (s.waiting) return setNote("Waiting for the video."); if (s.end) return setNote("The video has ended."); setNote(""); setState(s); setLog((l) => { const old = l.length && s.tick < l[0].tick ? [] : l, now = s.events.filter((x: MatchEvent) => x.confidence >= 0.4).reverse(); return now.length || old !== l ? [...now, ...old].slice(0, 7) : l; }); };
      b.onmessage = async (e) => { if (e.data.byteLength < 5) return; const t = new DataView(e.data).getUint32(0), p = await createImageBitmap(new Blob([e.data.slice(4)], { type: "image/jpeg" })), m = pics.current; m.set(t, p); for (const k of m.keys()) if (m.size > 30 || k > t) { m.get(k)?.close(); m.delete(k); } else break; };
      a.onclose = () => { if (!dead) { setNote("The live feed dropped. Reconnecting."); b.close(); retry = setTimeout(open, 1500); } };
    };
    open(); return () => { dead = true; clearTimeout(retry); a?.close(); b?.close(); };
  }, [info]);
  if (state?.ball.controlled_by) last.current = state.ball.controlled_by;
  const chosen = pick ?? state?.ball.controlled_by ?? last.current ?? null, me = useMemo(() => state?.players.find((p) => p.id === chosen) ?? null, [state, chosen]);
  const draw = useCallback(() => {
    if (state && pitch.current) drawPitch(pitch.current, state, chosen);
    if (info && camera.current) { let best: ImageBitmap | null = null, gap = 1e9; if (state) for (const [t, p] of pics.current) { const d = Math.abs(t - state.tick); if (d < gap) { gap = d; best = p; } } drawCamera(camera.current, best, state, info, chosen); }
  }, [state, info, chosen]);
  useEffect(() => { draw(); window.addEventListener("resize", draw); return () => window.removeEventListener("resize", draw); }, [draw]);
  const click = (e: React.MouseEvent<HTMLCanvasElement>) => {
    if (!state) return; const r = e.currentTarget.getBoundingClientRect(); let best: string | null = null, d = 26;
    for (const p of state.players) { const [u, v] = pitchPoint(r.width, p.x, p.y), q = Math.hypot(u - e.clientX + r.left, v - e.clientY + r.top); if (q < d) { d = q; best = p.id; } }
    setPick(best);
  };
  const receivers = Object.entries(me?.next_receiver ?? {}).slice(0, 3), ps = me?.pressure;
  return (
    <main>
      <header><h1>Pitchstate</h1><p className="lead">{state ? `${info?.title}. ${clock(state.tick)} into the video, ${(state.delay ?? 0).toFixed(1)} seconds behind the camera.` : info?.title ?? "Football video turned into match state, live."}</p><p className="note" role="status">{note || (state?.gap ? "Video was missing here, so everything shown is an estimate." : "\u00a0")}</p></header>
      <canvas ref={camera} className="camera" style={{ aspectRatio: info ? undefined : "5.8" }} aria-label="Camera picture with every tracked player outlined" />
      <div className="columns">
        <section>
          <canvas ref={pitch} className="pitch" onClick={click} aria-label="Pitch seen from above. Click a player to follow them." />
          <p className="key"><span><i className="dot home" /> Home</span><span><i className="dot away" /> Away</span><span><i className="dot ring" /> Hidden, position estimated</span><span><i className="wedge" /> Where the body faces</span><span><i className="bar" /> Nearest pressure</span></p>
          <p className="actions"><button onClick={() => setPick(null)} disabled={!pick}>Follow the Ball</button><button onClick={() => setTable(!table)}>{table ? "Hide the Table" : "Show as a Table"}</button></p>
        </section>
        <section className="panel" aria-live="off">
          <h2>{me ? who(me.id) : "No Player Yet"}</h2>
          <dl>
            <div><dt>Position</dt><dd>{me ? how(me.position) : "Not known"}</dd></div>
            <div><dt>Moving</dt><dd>{me ? (me.speed < 0.7 ? "Standing" : `${(me.speed * 3.6).toFixed(0)} km/h`) : "Not known"}</dd></div>
            <div><dt>Body faces</dt><dd>{me?.facing != null ? `${compass(me.facing)[0].toUpperCase()}${compass(me.facing).slice(1)}, ${pct(me.facing_known.confidence)} sure` : "Not known"}</dd></div>
            <div><dt>Pressure</dt><dd>{ps?.by && ps.seconds !== null ? (ps.seconds > 3 ? "None within 3 seconds" : `${who(ps.by)} in ${ps.seconds.toFixed(1)} s${ps.side ? `, from ${ps.side === "front" ? "the front" : ps.side === "behind" ? "behind" : `their ${ps.side}`}` : ""}`) : "Not known"}</dd></div>
          </dl>
          <h3>{me && state?.ball.controlled_by === me.id ? "What Happens Next" : "If the Ball Came Now"}</h3>
          <ul className="bars">{PLAYS.map(([k, label]) => { const v = me?.next_play?.[k] ?? 0; return <li key={k} title={`${label}: ${pct(v)}`}><span>{label}</span><b><i style={{ width: `${v * 100}%`, background: me?.team === "away" ? "var(--away)" : "var(--home)" }} /></b><span className="num">{pct(v)}</span></li>; })}</ul>
          <h3>Likeliest Receivers</h3>
          <ul className="bars">{[0, 1, 2].map((i) => { const r = receivers[i]; return <li key={i}><span>{r ? who(r[0]) : "\u00a0"}</span><b><i style={{ width: `${(r?.[1] ?? 0) * 100}%`, background: me?.team === "away" ? "var(--away)" : "var(--home)" }} /></b><span className="num">{r ? pct(r[1]) : "\u00a0"}</span></li>; })}</ul>
        </section>
      </div>
      <section className="log"><h2>What Just Happened</h2><ol>{Array.from({ length: 7 }, (_, i) => { const e = log[i]; return <li key={i}><time>{e ? clock(e.tick) : "\u00a0"}</time><span>{e ? sentence(e) : "\u00a0"}</span><span className="sure">{e ? `${pct(e.confidence)} sure` : "\u00a0"}</span></li>; })}</ol></section>
      {table && state && <section className="wide"><h2>Every Player Right Now</h2><table><thead><tr><th>Player</th><th>Along the pitch, m</th><th>Across the pitch, m</th><th>Speed, km/h</th><th>Body direction</th><th>Pressure arrives in</th><th>Likeliest next play</th></tr></thead><tbody>{state.players.map((p) => { const b = p.next_play ? Object.entries(p.next_play).sort((a, c) => c[1] - a[1])[0] : null; return <tr key={p.id}><td>{who(p.id)}</td><td>{p.x.toFixed(1)}</td><td>{p.y.toFixed(1)}</td><td>{(p.speed * 3.6).toFixed(0)}</td><td>{p.facing === null ? "Not known" : `${p.facing}°`}</td><td>{p.pressure.seconds === null ? "None" : `${p.pressure.seconds.toFixed(1)} s`}</td><td>{b ? `${PLAYS.find((q) => q[0] === b[0])?.[1]}, ${pct(b[1])}` : "Not known"}</td></tr>; })}</tbody></table></section>}
    </main>
  );
}
