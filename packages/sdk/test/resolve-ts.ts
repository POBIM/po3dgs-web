// SPDX-License-Identifier: MIT
/** Lets Node load SDK modules that import each other without ".ts", the way the bundler does. */
import { registerHooks } from "node:module";

registerHooks({
  resolve(specifier, context, next) {
    const bare = specifier.startsWith(".") && !/\.[cm]?[jt]s$/.test(specifier);
    return next(bare ? `${specifier}.ts` : specifier, context);
  },
});
