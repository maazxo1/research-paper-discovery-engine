/**
 * Index files packed into the Worker, by their path in the static site (ADR-052). Empty in
 * tests and local development, where every file is read from the static assets. A deploy
 * replaces this module with a generated one (scripts/assemble-site.mjs).
 */
export const BUNDLED: Readonly<Record<string, ArrayBuffer>> = {};
