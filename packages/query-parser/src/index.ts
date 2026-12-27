export { type Clause, FIELDS, type Field, parse, print, type Query } from "./ast.js";
export { containsGroup, MAX_EXCLUDE_TERMS, type TermGroup } from "./exclude.js";
export {
  dropsWords,
  type Filters,
  type LexTerm,
  MAX_CLAUSES,
  MAX_FTS_TOKENS,
  MAX_LEX_TERMS,
  MAX_NAME_QUERY_WORDS,
  type NameGuess,
  type Plan,
  plan,
  type QueryClass,
  termCapWarning,
} from "./plan.js";
