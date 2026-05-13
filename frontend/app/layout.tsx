import type { Metadata } from "next";
import { Cormorant_Garamond, IBM_Plex_Sans } from "next/font/google";

import "@/app/globals.css";
import { appConfig } from "@/lib/config";

const display = Cormorant_Garamond({
  subsets: ["latin"],
  variable: "--font-display",
  weight: ["400", "500", "600"],
});

const sans = IBM_Plex_Sans({
  subsets: ["latin"],
  variable: "--font-sans",
  weight: ["400", "500"],
});

export const metadata: Metadata = {
  metadataBase: new URL(appConfig.siteUrl),
  title: "Hopper Studio",
  description: "Generate and publish Hopper-inspired scenes.",
  icons: {
    icon: "/favicon.svg",
  },
  openGraph: {
    title: "Hopper Studio",
    description: "Generate and publish Hopper-inspired scenes.",
    images: [
      {
        url: "/link-preview.png",
        width: 1476,
        height: 1202,
        alt: "Two Hopper-inspired framed paintings on a quiet gallery grid.",
      },
    ],
  },
  twitter: {
    card: "summary_large_image",
    title: "Hopper Studio",
    description: "Generate and publish Hopper-inspired scenes.",
    images: ["/link-preview.png"],
  },
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en">
      <body className={`${display.variable} ${sans.variable}`}>{children}</body>
    </html>
  );
}
