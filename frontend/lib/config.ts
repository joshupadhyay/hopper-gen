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

function withHttps(url: string) {
  if (/^https?:\/\//i.test(url)) {
    return url.replace(/\/$/, "");
  }

  return `https://${url.replace(/\/$/, "")}`;
}

function getSiteUrl() {
  const configuredUrl = process.env.NEXT_PUBLIC_SITE_URL;
  const isVercel = process.env.VERCEL === "1";

  if (configuredUrl && !(isVercel && configuredUrl.includes("localhost"))) {
    return withHttps(configuredUrl);
  }

  const vercelUrl = process.env.VERCEL_PROJECT_PRODUCTION_URL ?? process.env.VERCEL_URL;
  if (vercelUrl) {
    return withHttps(vercelUrl);
  }

  return "http://localhost:3000";
}

export const appConfig = {
  databaseUrl: process.env.DATABASE_URL,
  hopperEnv: process.env.HOPPER_ENV ?? process.env.NEXT_PUBLIC_HOPPER_ENV ?? "local",
  modalGenerateUrl: process.env.MODAL_GENERATE_URL,
  modalFileBaseUrl: process.env.MODAL_FILE_BASE_URL,
  modalKey: process.env.MODAL_KEY,
  modalSecret: process.env.MODAL_SECRET,
  sampleImageBaseUrl: process.env.SAMPLE_IMAGE_BASE_URL,
  siteUrl: getSiteUrl(),
  generationDefaults: {
    adapterName: process.env.HOPPER_ADAPTER_NAME ?? "v1",
    guidanceScale: getNumberEnv("HOPPER_GUIDANCE_SCALE", 7.5),
    numSteps: getNumberEnv("HOPPER_NUM_STEPS", 50),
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
