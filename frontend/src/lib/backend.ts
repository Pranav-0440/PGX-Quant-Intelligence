/**
 * Server-only helper for calling the internal `backend` service via Vercel Services binding.
 * Bindings resolve at runtime in server functions/components only — never during builds or middleware.
 */
export function getInternalBackendUrl(): string {
  const bound = process.env.BACKEND_URL?.trim();
  if (bound) return bound.replace(/\/$/, "");
  const pub = process.env.NEXT_PUBLIC_API_URL?.trim();
  if (pub) return pub.replace(/\/$/, "");
  throw new Error(
    "BACKEND_URL service binding is not available. Run via `vercel dev` or deploy with root vercel.json Services."
  );
}

export async function fetchBackendServer<T>(
  path: string,
  init?: RequestInit
): Promise<T> {
  const base = getInternalBackendUrl();
  const target = new URL(path.replace(/^\//, ""), `${base}/`);
  const res = await fetch(target, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers || {}),
    },
    cache: "no-store",
  });
  if (!res.ok) {
    throw new Error(`Backend service error HTTP ${res.status} on ${target.pathname}`);
  }
  return res.json() as Promise<T>;
}
