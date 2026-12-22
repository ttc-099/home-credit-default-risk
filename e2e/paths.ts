// Single source of truth for the site URL. Tests navigate with ROOT so paths work both
// on GitHub Pages (/home-credit-default-risk/) and on a local http.server (/).
export const BASE =
  process.env.CDRM_BASE_URL || "https://ttc-099.github.io/home-credit-default-risk/";
export const ORIGIN = new URL(BASE).origin;
export const ROOT = new URL(BASE).pathname.endsWith("/")
  ? new URL(BASE).pathname
  : new URL(BASE).pathname + "/";
