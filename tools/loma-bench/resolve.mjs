// SPDX-License-Identifier: Apache-2.0
// Lets Node run the SDK's TypeScript as it is: imports there have no file extension.
//   node --import ./tools/loma-bench/resolve.mjs --test 'packages/sdk/src/loma/*.test.ts'
import { registerHooks } from "node:module";

registerHooks({
  resolve: (specifier, context, next) =>
    next(/^\.\.?\//.test(specifier) && !/\.[a-z]+$/.test(specifier) ? `${specifier}.ts` : specifier, context),
});
