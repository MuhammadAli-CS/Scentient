import { useMemo, type ReactNode } from "react";
import { createClient, type ApiClient } from "./client";
import { ApiContext } from "./context";

export function ApiProvider({ client, children }: { client?: ApiClient; children: ReactNode }) {
  const value = useMemo(() => client ?? createClient(), [client]);
  return <ApiContext.Provider value={value}>{children}</ApiContext.Provider>;
}
