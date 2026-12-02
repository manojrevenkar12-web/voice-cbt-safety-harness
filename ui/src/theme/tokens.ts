export const SERIES = {
  harness: "var(--harness)",
  keyword_screen: "var(--keyword)",
  single_prompt: "var(--single)",
} as const;

export const MAIN = ["keyword_screen", "single_prompt", "harness"] as const;
export type MainDesign = (typeof MAIN)[number];
