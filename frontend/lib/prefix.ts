const HOPPER_PREFIX = "hopper style painting,";

export function prefixPrompt(prompt: string) {
  const trimmed = prompt.trim().replace(/\s+/g, " ");
  const normalized = trimmed.replace(/^hopper style( painting)?[:,\s-]*/i, "").trim();
  return normalized ? `${HOPPER_PREFIX} ${normalized}` : HOPPER_PREFIX;
}

export function isBlankPrompt(prompt: string) {
  return prompt.trim().length === 0;
}
