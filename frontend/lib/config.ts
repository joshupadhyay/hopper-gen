function getNumberEnv(name: string, fallback: number) {
  const value = process.env[name];
  if (!value) {
    return fallback;
  }
  const parsed = Number(value);
  if (Number.isNaN(parsed)) {
    throw new Error(`Invalid numeric environment variable: ${name}`);
  }
  return parsed;
}

export const appConfig = {
  databaseUrl: process.env.DATABASE_URL,
  hopperEnv: process.env.HOPPER_ENV ?? process.env.NEXT_PUBLIC_HOPPER_ENV ?? "local",
  modalGenerateUrl: process.env.MODAL_GENERATE_URL,
  modalFileBaseUrl: process.env.MODAL_FILE_BASE_URL,
  modalKey: process.env.MODAL_KEY,
  modalSecret: process.env.MODAL_SECRET,
  r2PublicBaseUrl: process.env.R2_PUBLIC_BASE_URL,
  sampleImageBaseUrl: process.env.SAMPLE_IMAGE_BASE_URL,
  siteUrl: process.env.NEXT_PUBLIC_SITE_URL ?? "http://localhost:3000",
  webhookSecret: process.env.WEBHOOK_SECRET,
  xClientId: process.env.X_CLIENT_ID ?? process.env.TWITTER_CLIENT_ID,
  xClientSecret: process.env.X_CLIENT_SECRET ?? process.env.TWITTER_CLIENT_SECRET,
  xAuthScope: process.env.X_AUTH_SCOPE ?? "users.read tweet.read",
  generationDefaults: {
    adapterName: process.env.HOPPER_ADAPTER_NAME ?? "v1",
    guidanceScale: getNumberEnv("HOPPER_GUIDANCE_SCALE", 7.5),
    numSteps: getNumberEnv("HOPPER_NUM_STEPS", 60),
    width: getNumberEnv("HOPPER_WIDTH", 1024),
    height: getNumberEnv("HOPPER_HEIGHT", 1024),
  },
};

export function requireConfigValue(
  value: string | undefined,
  name: keyof typeof appConfig | string,
) {
  if (!value) {
    throw new Error(`Missing environment variable: ${name}`);
  }

  return value;
}
