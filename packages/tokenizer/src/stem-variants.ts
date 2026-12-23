/**
 * Alternative stemmers for the tokenizer ablation (doc 08 §4, step 2.6). Production uses
 * Snowball English (Porter2); these exist only to measure that choice on our own data.
 */

/** No stemming: the folded word itself. */
export function identityStem(word: string): string {
  return word;
}

/**
 * Harman's S-stemmer (JASIS 1991, "How effective is suffixing?"): conflates only plural
 * forms. The first rule whose condition holds is applied, and only that one.
 */
export function sStem(word: string): string {
  if (word.endsWith("ies") && !word.endsWith("eies") && !word.endsWith("aies"))
    return `${word.slice(0, -3)}y`;
  if (
    word.endsWith("es") &&
    !word.endsWith("aes") &&
    !word.endsWith("ees") &&
    !word.endsWith("oes")
  )
    return word.slice(0, -1);
  if (word.endsWith("s") && !word.endsWith("us") && !word.endsWith("ss")) return word.slice(0, -1);
  return word;
}
