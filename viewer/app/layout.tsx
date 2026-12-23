import "./globals.css";
import type { Metadata } from "next";
export const metadata: Metadata = { title: "Pitchstate", description: "Football video turned into match state, live" };
export default function Layout({ children }: { children: React.ReactNode }) { return <html lang="en"><body>{children}</body></html>; }
