import type { NextConfig } from "next";

const nextConfig: NextConfig = {
  images: {
    qualities: [70, 82],
    remotePatterns: [
      {
        protocol: "https",
        hostname: "pub-5563fe22cc5441c89e2a407ce1181195.r2.dev",
        pathname: "/outputs/**",
      },
      {
        protocol: "https",
        hostname: "images.hopper.joshupadhyay.com",
        pathname: "/outputs/**",
      },
    ],
  },
  typedRoutes: true,
};

export default nextConfig;
