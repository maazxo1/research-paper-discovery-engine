import { memorySource } from "@rpde/index-access";
import { expect, it } from "vitest";
import { bundledFirst } from "../src/index-state.js";

it("reads packed index files without a request, and all others from the static assets", async () => {
  const asked: string[] = [];
  const assets = memorySource([
    { path: "idx/a.bin", bytes: Uint8Array.of(9) },
    { path: "idx/b.bin", bytes: Uint8Array.of(2) },
  ]);
  const source = bundledFirst(
    { "idx/a.bin": Uint8Array.of(1).buffer },
    {
      get: (path) => {
        asked.push(path);
        return assets.get(path);
      },
    },
  );
  expect(await source.get("idx/a.bin")).toEqual(Uint8Array.of(1));
  expect(await source.get("idx/b.bin")).toEqual(Uint8Array.of(2));
  expect(await source.get("idx/c.bin")).toBeNull();
  expect(asked).toEqual(["idx/b.bin", "idx/c.bin"]);
});
