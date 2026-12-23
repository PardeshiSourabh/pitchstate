import { Live } from "./live";
export default async function Page({ searchParams }: { searchParams: Promise<{ match?: string }> }) { return <Live wanted={(await searchParams).match ?? null} />; }
