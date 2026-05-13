"use client";

import Image from "next/image";
import Link from "next/link";
import {
  FormEvent,
  PointerEvent,
  WheelEvent,
  useEffect,
  useMemo,
  useRef,
  useState,
} from "react";
import type { CSSProperties } from "react";

import type { OutputGalleryImage } from "@/lib/output-gallery";
import { cn } from "@/lib/utils";

type Props = {
  artworks: OutputGalleryImage[];
  initialGeneratedArtworks?: OutputGalleryImage[];
  initialSelectedId?: string | null;
  initialCompose?: boolean;
};

type GalleryArtwork = OutputGalleryImage;

type FrameTone = {
  id: string;
  name: string;
};

type CanvasChunk = {
  x: number;
  y: number;
  key: string;
};

type CanvasArtworkPlacement = {
  key: string;
  artwork: GalleryArtwork;
  x: number;
  y: number;
};

type CanvasOnboardingPlacement = {
  key: string;
  x: number;
  y: number;
};

type GenerateResponse = {
  callId: string;
  runName: string;
  generationId: string;
  error?: string;
};

type GenerationStatusResponse =
  | {
      status: "pending";
    }
  | {
      status: "complete";
      generationId?: string;
      imageUrl: string;
      previewUrl?: string | null;
      width?: number;
      height?: number;
    }
  | {
      status: "failed";
      error?: string;
    };

const FRAME_TONES: FrameTone[] = [
  { id: "birch", name: "White birch" },
  { id: "dark-wood", name: "Dark wood" },
  { id: "gold-ornate", name: "Gold ornate" },
  { id: "metal", name: "Metal" },
  { id: "frameless", name: "Frameless" },
];

const LAYOUT_SEED_STORAGE_KEY = "hopper-gallery-layout-seed";
const LAYOUT_SEED_TTL_MS = 60 * 60 * 1000;
const ONBOARDING_DISMISSED_STORAGE_KEY = "hopper-gallery-empty-onboarding-dismissed-v2";
const OWNER_TOKEN_STORAGE_KEY = "hopper-gallery-owner-token";
const OWNER_TOKEN_HEADER = "x-hopper-owner-token";
const X_PROFILE_COOKIE = "hopper_x_profile";
const FOCUS_SCROLL_DURATION_MS = 760;
const PERSONAL_SITE_URL = "https://joshupadhyay.xyz";
const HEADER_HIDE_DELAY_MS = 4800;
const HEADER_REVEAL_ZONE_PX = 96;
const ONBOARDING_AUTO_DISMISS_MS = 6500;
const GENERATION_FRAME_TIP_MS = 2000;
const CANVAS_SIZE = 160000;
const CANVAS_ORIGIN = CANVAS_SIZE / 2;
const CANVAS_ZOOM_MIN = 0.5;
const CANVAS_ZOOM_MAX = 1.25;
const CANVAS_ZOOM_DEFAULT = 0.7;
const CHUNK_WIDTH = 1800;
const CHUNK_HEIGHT = 1400;
const CHUNK_BUFFER = 1;
const IMAGES_PER_CHUNK = 8;
const CHUNK_COLUMNS = 4;
const CHUNK_ROWS = 2;
const ONBOARDING_MESSAGE =
  "Click an image to expand it. Use the plus button to generate your own masterpiece";
const FIRST_VISIT_GUIDE_ITEMS = [
  "Drag the canvas to move around the museum. Use two fingers or command-scroll to zoom.",
  "Click any artwork to bring it forward and see the wall label.",
  "Press the plus button to write a prompt, then submit it to create an image.",
];
const ONBOARDING_PLACEMENT: CanvasOnboardingPlacement = {
  key: "onboarding:center",
  x: CANVAS_ORIGIN - 210,
  y: CANVAS_ORIGIN - 110,
};

function modulo(index: number, length: number) {
  return ((index % length) + length) % length;
}

function titleFromId(id: string) {
  return id
    .split("-")
    .filter(Boolean)
    .map((part) => part.charAt(0).toUpperCase() + part.slice(1))
    .join(" ");
}

function titleFromPrompt(prompt: string) {
  const words = prompt
    .replace(/[^\w\s-]/g, " ")
    .replace(/\s+/g, " ")
    .trim()
    .split(" ")
    .filter(Boolean)
    .slice(0, 5);

  if (words.length === 0) return "Untitled";

  return words
    .map((word) => word.charAt(0).toUpperCase() + word.slice(1).toLowerCase())
    .join(" ");
}

function formatArtworkDate(date: Date | string) {
  return new Intl.DateTimeFormat("en", {
    month: "short",
    day: "numeric",
    year: "numeric",
  }).format(new Date(date));
}

function formatMuseumDate(date: Date | string) {
  return new Intl.DateTimeFormat("en", {
    month: "long",
    day: "numeric",
    year: "numeric",
  }).format(new Date(date));
}

function framePreviewClassName(frameId: string) {
  return cn(
    "pointer-events-none absolute transition-[opacity,transform] duration-500 ease-out",
    frameId === "birch" &&
      "-inset-[15px] border-[15px] border-[#d9cbb4] shadow-[inset_0_0_0_2px_rgba(112,85,47,0.18),0_34px_76px_rgba(33,28,24,0.18)]",
    frameId === "dark-wood" &&
      "-inset-[15px] border-[15px] border-[#251912] shadow-[inset_0_0_0_2px_#6b4d31,inset_0_0_0_6px_#1a120d,0_34px_76px_rgba(33,28,24,0.24)]",
    frameId === "gold-ornate" &&
      "-inset-[17px] border-[17px] border-[#b9852c] shadow-[inset_0_0_0_4px_rgba(255,246,188,0.75),0_34px_76px_rgba(70,48,19,0.24)] [border-style:ridge]",
    frameId === "metal" &&
      "-inset-[13px] border-[13px] border-[#a9adb0] shadow-[inset_0_0_0_2px_#d7dbdc,inset_0_0_0_5px_#747a7e,0_34px_76px_rgba(33,28,24,0.18)]",
    frameId === "frameless" && "hidden",
  );
}

function frameIndexForId(frameId: string) {
  const index = FRAME_TONES.findIndex((frame) => frame.id === frameId);
  return index >= 0 ? index : 0;
}

function createLayoutSeed() {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return crypto.randomUUID();
  }

  return `${Date.now()}-${Math.random().toString(36).slice(2)}`;
}

function readOwnerToken() {
  if (typeof window === "undefined") return "";

  const storedToken = window.localStorage.getItem(OWNER_TOKEN_STORAGE_KEY);
  if (storedToken) return storedToken;

  const nextToken = createLayoutSeed();
  window.localStorage.setItem(OWNER_TOKEN_STORAGE_KEY, nextToken);
  return nextToken;
}

function readCookie(name: string) {
  if (typeof document === "undefined") return null;

  const match = document.cookie
    .split("; ")
    .find((cookie) => cookie.startsWith(`${name}=`));

  return match ? decodeURIComponent(match.split("=").slice(1).join("=")) : null;
}

function decodeBase64UrlJson<T>(value: string) {
  try {
    const normalized = value.replace(/-/g, "+").replace(/_/g, "/");
    const padded = normalized.padEnd(
      normalized.length + ((4 - (normalized.length % 4)) % 4),
      "=",
    );

    return JSON.parse(window.atob(padded)) as T;
  } catch {
    return null;
  }
}

function absoluteUrl(pathOrUrl: string) {
  if (/^https?:\/\//i.test(pathOrUrl)) return pathOrUrl;
  const baseUrl =
    process.env.NEXT_PUBLIC_SITE_URL ??
    (typeof window === "undefined" ? "https://hopper-gen-zeta.vercel.app" : window.location.origin);
  return new URL(pathOrUrl, baseUrl).toString();
}

function selectedArtworkUrl(artwork: OutputGalleryImage) {
  if (!artwork.published && artwork.generationId) {
    return `/generation/${artwork.generationId}`;
  }

  if (artwork.published && artwork.shareUrl) {
    if (artwork.shareUrl.startsWith("/")) {
      return artwork.shareUrl;
    }

    try {
      return new URL(artwork.shareUrl).pathname;
    } catch {
      return null;
    }
  }

  return null;
}

function xProfileUrl(attribution: string | null | undefined) {
  const handle = attribution?.trim().match(/^@([A-Za-z0-9_]{1,15})$/)?.[1];

  if (handle?.toLowerCase() === "hopbot") {
    return null;
  }

  return handle ? `https://twitter.com/${handle}` : null;
}

function xHandleFromAttribution(attribution: string | null | undefined) {
  return attribution?.trim().match(/^@([A-Za-z0-9_]{1,15})$/)?.[0] ?? null;
}

function xShareIntentUrl(artwork: OutputGalleryImage) {
  const shareTarget =
    artwork.shareUrl ?? (artwork.published ? `/artwork/${artwork.id}` : artwork.imageUrl);
  const link = absoluteUrl(shareTarget);
  const author = (xHandleFromAttribution(artwork.attribution) ?? artwork.attribution) || "anonymous";
  const shareText = `enjoying "${artwork.title}" by ${author} on the Impressionist Museum\n\n`;
  const intentUrl = new URL("https://twitter.com/intent/tweet");
  intentUrl.searchParams.set("text", shareText);
  intentUrl.searchParams.set("url", link);

  return intentUrl.toString();
}

function downloadFilename(artwork: OutputGalleryImage) {
  const base = (artwork.title || titleFromId(artwork.id))
    .toLowerCase()
    .replace(/[^a-z0-9]+/g, "-")
    .replace(/^-|-$/g, "");

  return `${base || "hopper-artwork"}.png`;
}

function downloadHref(artwork: OutputGalleryImage) {
  return artwork.published ? `/artwork/${artwork.id}/download` : artwork.imageUrl;
}

function ArtworkAttribution({ value }: { value: string | null | undefined }) {
  const attribution = value?.trim() || "anonymous";
  const profileUrl = xProfileUrl(attribution);

  if (!profileUrl) {
    return <>{attribution}</>;
  }

  return (
    <span className="museum-artist-line">
      <a className="museum-artist-link" href={profileUrl} target="_blank" rel="noreferrer">
        {attribution}
      </a>
      <span className="x-signed-mark" aria-label="Signed with X" title="Signed with X">
        ✓
      </span>
    </span>
  );
}

function readLayoutSeed() {
  if (typeof window === "undefined") return null;

  const storedValue = window.localStorage.getItem(LAYOUT_SEED_STORAGE_KEY);
  const now = Date.now();

  if (storedValue) {
    try {
      const parsed = JSON.parse(storedValue) as { seed?: unknown; createdAt?: unknown };

      if (
        typeof parsed.seed === "string" &&
        typeof parsed.createdAt === "number" &&
        now - parsed.createdAt < LAYOUT_SEED_TTL_MS
      ) {
        return parsed.seed;
      }
    } catch {
      window.localStorage.setItem(
        LAYOUT_SEED_STORAGE_KEY,
        JSON.stringify({ seed: storedValue, createdAt: now }),
      );
      return storedValue;
    }
  }

  const nextSeed = createLayoutSeed();
  window.localStorage.setItem(
    LAYOUT_SEED_STORAGE_KEY,
    JSON.stringify({ seed: nextSeed, createdAt: now }),
  );
  return nextSeed;
}

function hasStoredLayoutSeed() {
  if (typeof window === "undefined") return true;

  return window.localStorage.getItem(LAYOUT_SEED_STORAGE_KEY) !== null;
}

function readOnboardingDismissed() {
  if (typeof window === "undefined") return true;

  return window.localStorage.getItem(ONBOARDING_DISMISSED_STORAGE_KEY) === "true";
}

function writeOnboardingDismissed() {
  if (typeof window === "undefined") return;

  window.localStorage.setItem(ONBOARDING_DISMISSED_STORAGE_KEY, "true");
}

function hashString(value: string) {
  let hash = 2166136261;

  for (let index = 0; index < value.length; index += 1) {
    hash ^= value.charCodeAt(index);
    hash = Math.imul(hash, 16777619);
  }

  return hash >>> 0;
}

function seededUnit(seed: string) {
  return hashString(seed) / 2 ** 32;
}

function chunkKey(chunkX: number, chunkY: number) {
  return `${chunkX}:${chunkY}`;
}

function clampCanvasZoom(value: number) {
  return Math.min(CANVAS_ZOOM_MAX, Math.max(CANVAS_ZOOM_MIN, value));
}

function getVisibleChunks(viewport: HTMLDivElement, canvasZoom: number): CanvasChunk[] {
  const bufferX = CHUNK_WIDTH * CHUNK_BUFFER;
  const bufferY = CHUNK_HEIGHT * CHUNK_BUFFER;
  const worldLeft = viewport.scrollLeft / canvasZoom - CANVAS_ORIGIN - bufferX;
  const worldTop = viewport.scrollTop / canvasZoom - CANVAS_ORIGIN - bufferY;
  const worldRight =
    (viewport.scrollLeft + viewport.clientWidth) / canvasZoom - CANVAS_ORIGIN + bufferX;
  const worldBottom =
    (viewport.scrollTop + viewport.clientHeight) / canvasZoom - CANVAS_ORIGIN + bufferY;
  const startX = Math.floor(worldLeft / CHUNK_WIDTH);
  const endX = Math.floor(worldRight / CHUNK_WIDTH);
  const startY = Math.floor(worldTop / CHUNK_HEIGHT);
  const endY = Math.floor(worldBottom / CHUNK_HEIGHT);
  const chunks: CanvasChunk[] = [];

  for (let y = startY; y <= endY; y += 1) {
    for (let x = startX; x <= endX; x += 1) {
      chunks.push({ x, y, key: chunkKey(x, y) });
    }
  }

  return chunks;
}

function buildChunkPlacements(
  artworks: GalleryArtwork[],
  layoutSeed: string | null,
  chunks: CanvasChunk[],
) {
  if (!layoutSeed || artworks.length === 0) return [];

  return chunks.flatMap((chunk) => {
    return Array.from({ length: IMAGES_PER_CHUNK }, (_, slot): CanvasArtworkPlacement => {
      const artworkIndex = hashString(`${layoutSeed}:${chunk.key}:${slot}:artwork`) % artworks.length;
      const artwork = artworks[artworkIndex];
      const col = slot % CHUNK_COLUMNS;
      const row = Math.floor(slot / CHUNK_COLUMNS) % CHUNK_ROWS;
      const cellWidth = CHUNK_WIDTH / CHUNK_COLUMNS;
      const cellHeight = CHUNK_HEIGHT / CHUNK_ROWS;
      const jitterX = seededUnit(`${layoutSeed}:${chunk.key}:${slot}:x`) * cellWidth * 0.46;
      const jitterY = seededUnit(`${layoutSeed}:${chunk.key}:${slot}:y`) * cellHeight * 0.44;

      return {
        key: `${chunk.key}:${slot}:${artwork.id}`,
        artwork,
        x: CANVAS_ORIGIN + chunk.x * CHUNK_WIDTH + col * cellWidth + cellWidth * 0.18 + jitterX,
        y: CANVAS_ORIGIN + chunk.y * CHUNK_HEIGHT + row * cellHeight + cellHeight * 0.14 + jitterY,
      };
    });
  });
}

function easeInOutCubic(progress: number) {
  return progress < 0.5
    ? 4 * progress * progress * progress
    : 1 - Math.pow(-2 * progress + 2, 3) / 2;
}

function scrollViewportTo(viewport: HTMLDivElement, left: number, top: number) {
  const startLeft = viewport.scrollLeft;
  const startTop = viewport.scrollTop;
  const deltaLeft = left - startLeft;
  const deltaTop = top - startTop;
  const startedAt = performance.now();

  // Native smooth scrolling has browser-defined timing; this keeps focus motion tunable.
  function step(now: number) {
    const progress = Math.min(1, (now - startedAt) / FOCUS_SCROLL_DURATION_MS);
    const eased = easeInOutCubic(progress);
    viewport.scrollLeft = startLeft + deltaLeft * eased;
    viewport.scrollTop = startTop + deltaTop * eased;

    if (progress < 1) {
      requestAnimationFrame(step);
    }
  }

  requestAnimationFrame(step);
}

function sleep(milliseconds: number) {
  return new Promise((resolve) => window.setTimeout(resolve, milliseconds));
}

async function readJsonResponse<T>(response: Response): Promise<T> {
  const contentType = response.headers.get("content-type") ?? "";

  if (contentType.includes("application/json")) {
    return (await response.json()) as T;
  }

  const body = await response.text();
  const preview = body.replace(/\s+/g, " ").trim().slice(0, 160);
  throw new Error(
    `Request failed with ${response.status}. Expected JSON but received ${
      contentType || "an unknown content type"
    }${preview ? `: ${preview}` : "."}`,
  );
}

export function HomepageClient({
  artworks,
  initialGeneratedArtworks = [],
  initialSelectedId = null,
  initialCompose = false,
}: Props) {
  const viewportRef = useRef<HTMLDivElement | null>(null);
  const headerTimerRef = useRef<number | null>(null);
  const generationTipTimerRef = useRef<number | null>(null);
  const dragRef = useRef({
    pointerId: 0,
    isDragging: false,
    startX: 0,
    startY: 0,
    scrollLeft: 0,
    scrollTop: 0,
  });
  const activePointersRef = useRef(
    new Map<number, { clientX: number; clientY: number; pointerType: string }>(),
  );
  const pinchRef = useRef({
    isPinching: false,
    startDistance: 0,
    startZoom: 1,
  });
  const [selectedId, setSelectedId] = useState<string | null>(initialSelectedId);
  const [selectedTileKey, setSelectedTileKey] = useState<string | null>(null);
  const [isHeaderVisible, setIsHeaderVisible] = useState(true);
  const [layoutSeed, setLayoutSeed] = useState<string | null>(null);
  const [visibleChunks, setVisibleChunks] = useState<CanvasChunk[]>([]);
  const [frameIndex, setFrameIndex] = useState(0);
  const [isComposing, setIsComposing] = useState(initialCompose);
  const [title, setTitle] = useState(initialGeneratedArtworks[0]?.title ?? "");
  const [description, setDescription] = useState("");
  const [author, setAuthor] = useState("");
  const [showFrameHint, setShowFrameHint] = useState(false);
  const [isTwitterConnectPending, setIsTwitterConnectPending] = useState(false);
  const [ownerToken, setOwnerToken] = useState("");
  const [generatedArtworks, setGeneratedArtworks] =
    useState<OutputGalleryImage[]>(initialGeneratedArtworks);
  const [isPromptOpen, setIsPromptOpen] = useState(false);
  const [generationPrompt, setGenerationPrompt] = useState("");
  const [isGenerating, setIsGenerating] = useState(false);
  const [canvasZoom, setCanvasZoom] = useState(CANVAS_ZOOM_DEFAULT);
  const [showGenerationFrameTip, setShowGenerationFrameTip] = useState(false);
  const [isFinalizing, setIsFinalizing] = useState(false);
  const [generationError, setGenerationError] = useState<string | null>(null);
  const [generationStatus, setGenerationStatus] = useState<string | null>(null);
  const [finalizeError, setFinalizeError] = useState<string | null>(null);
  const [isOnboardingDismissed, setIsOnboardingDismissed] = useState(true);
  const [showFirstVisitGuide, setShowFirstVisitGuide] = useState(false);

  const galleryArtworks = useMemo<GalleryArtwork[]>(
    () => [...generatedArtworks, ...artworks],
    [artworks, generatedArtworks],
  );
  const selectedArtwork = useMemo(
    () =>
      selectedId ? galleryArtworks.find((artwork) => artwork.id === selectedId) ?? null : null,
    [galleryArtworks, selectedId],
  );
  const selectedShareUrl = selectedArtwork ? xShareIntentUrl(selectedArtwork) : null;
  const canvasPlacements = useMemo(
    () => buildChunkPlacements(galleryArtworks, layoutSeed, visibleChunks),
    [galleryArtworks, layoutSeed, visibleChunks],
  );
  const activeFrame = FRAME_TONES[frameIndex];
  const previousFrame = FRAME_TONES[modulo(frameIndex - 1, FRAME_TONES.length)];
  const nextFrame = FRAME_TONES[modulo(frameIndex + 1, FRAME_TONES.length)];
  const generatedImageCount = galleryArtworks.length;
  const shouldShowOnboarding =
    generatedArtworks.length === 0 && !isOnboardingDismissed && !showFirstVisitGuide;
  const isDraftSelected = Boolean(
    selectedArtwork &&
      !selectedArtwork.published &&
      selectedArtwork.isDraft &&
      selectedArtwork.generationId,
  );
  const isAuthorSignedWithX = Boolean(xProfileUrl(author));

  function updateVisibleChunks() {
    const viewport = viewportRef.current;
    if (!viewport) return;

    // Future DB/API version: request these chunk coordinates from /api/gallery/chunk.
    setVisibleChunks(getVisibleChunks(viewport, canvasZoom));
  }

  function showFrameSelectionTip() {
    if (generationTipTimerRef.current) {
      window.clearTimeout(generationTipTimerRef.current);
    }

    setShowGenerationFrameTip(true);
    generationTipTimerRef.current = window.setTimeout(() => {
      setShowGenerationFrameTip(false);
    }, GENERATION_FRAME_TIP_MS);
  }

  function updateCanvasZoom(nextZoom: number, anchor?: { clientX: number; clientY: number }) {
    const viewport = viewportRef.current;

    setCanvasZoom((currentZoom) => {
      const clampedZoom = clampCanvasZoom(nextZoom);
      if (clampedZoom === currentZoom) return currentZoom;

      if (viewport) {
        const viewportRect = viewport.getBoundingClientRect();
        const anchorX = anchor ? anchor.clientX - viewportRect.left : viewport.clientWidth / 2;
        const anchorY = anchor ? anchor.clientY - viewportRect.top : viewport.clientHeight / 2;
        const focalX = (viewport.scrollLeft + anchorX) / currentZoom;
        const focalY = (viewport.scrollTop + anchorY) / currentZoom;

        requestAnimationFrame(() => {
          viewport.scrollLeft = Math.max(0, focalX * clampedZoom - anchorX);
          viewport.scrollTop = Math.max(0, focalY * clampedZoom - anchorY);
          setVisibleChunks(getVisibleChunks(viewport, clampedZoom));
        });
      }

      return clampedZoom;
    });
  }

  useEffect(() => {
    const viewport = viewportRef.current;
    if (!viewport) return;

    const hadStoredLayoutSeed = hasStoredLayoutSeed();

    setLayoutSeed(readLayoutSeed());
    setIsOnboardingDismissed(readOnboardingDismissed());
    setShowFirstVisitGuide((current) => current || !hadStoredLayoutSeed);

    // Start visitors near world-space 0,0 with room to pan in every direction.
    viewport.scrollTo({
      left: Math.max(0, CANVAS_ORIGIN * canvasZoom - viewport.clientWidth / 2),
      top: Math.max(0, CANVAS_ORIGIN * canvasZoom - viewport.clientHeight / 2),
      behavior: "instant",
    });
    requestAnimationFrame(updateVisibleChunks);
  }, []);

  useEffect(() => {
    return () => {
      if (generationTipTimerRef.current) {
        window.clearTimeout(generationTipTimerRef.current);
      }
    };
  }, []);

  useEffect(() => {
    setOwnerToken(readOwnerToken());
  }, []);

  useEffect(() => {
    const params = new URLSearchParams(window.location.search);
    const xHandle = params.get("xHandle");

    if (xHandle) {
      setAuthor(xHandle);
      params.delete("xAuth");
      params.delete("xHandle");
      const query = params.toString();
      window.history.replaceState(
        null,
        "",
        `${window.location.pathname}${query ? `?${query}` : ""}${window.location.hash}`,
      );
      return;
    }

    const profileCookie = readCookie(X_PROFILE_COOKIE);
    const profile = profileCookie
      ? decodeBase64UrlJson<{ username?: string }>(profileCookie)
      : null;

    if (profile?.username) {
      setAuthor(`@${profile.username}`);
    }
  }, []);

  useEffect(() => {
    function clearHeaderTimer() {
      if (headerTimerRef.current) {
        window.clearTimeout(headerTimerRef.current);
      }
    }

    // The header should feel discoverable, not sticky: reveal near the top, then drift away.
    function scheduleHeaderHide() {
      clearHeaderTimer();
      headerTimerRef.current = window.setTimeout(() => {
        setIsHeaderVisible(false);
      }, HEADER_HIDE_DELAY_MS);
    }

    function onMouseMove(event: MouseEvent) {
      if (event.clientY <= HEADER_REVEAL_ZONE_PX) {
        setIsHeaderVisible(true);
        scheduleHeaderHide();
      }
    }

    scheduleHeaderHide();
    window.addEventListener("mousemove", onMouseMove);

    return () => {
      clearHeaderTimer();
      window.removeEventListener("mousemove", onMouseMove);
    };
  }, []);

  useEffect(() => {
    function onKeyDown(event: KeyboardEvent) {
      if (!selectedArtwork) return;

      const target = event.target as HTMLElement | null;
      const isTyping =
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.isContentEditable;

      if (isTyping) return;

      if (event.key === "ArrowRight" && isDraftSelected) {
        event.preventDefault();
        setFrameIndex((current) => modulo(current + 1, FRAME_TONES.length));
      }

      if (event.key === "ArrowLeft" && isDraftSelected) {
        event.preventDefault();
        setFrameIndex((current) => modulo(current - 1, FRAME_TONES.length));
      }

      if (event.key === "Enter" && isDraftSelected) {
        event.preventDefault();
        setIsComposing(true);
      }

      if (event.key === "Escape") {
        event.preventDefault();
        clearSelectedArtwork();
      }
    }

    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, [isDraftSelected, selectedArtwork]);

  useEffect(() => {
    if (!selectedArtwork || !isDraftSelected || isComposing) {
      setShowFrameHint(false);
      return;
    }

    setShowFrameHint(true);
    const timer = window.setTimeout(() => setShowFrameHint(false), 4000);

    return () => window.clearTimeout(timer);
  }, [isDraftSelected, selectedArtwork, isComposing]);

  useEffect(() => {
    if (!shouldShowOnboarding) return;

    const dismissTimer = window.setTimeout(() => {
      writeOnboardingDismissed();
      setIsOnboardingDismissed(true);
    }, ONBOARDING_AUTO_DISMISS_MS);

    return () => window.clearTimeout(dismissTimer);
  }, [shouldShowOnboarding]);

  function clearSelectedArtwork() {
    const shouldResetUrl = selectedArtwork?.published;

    setIsComposing(false);
    setSelectedId(null);
    setSelectedTileKey(null);

    if (shouldResetUrl && window.location.pathname.startsWith("/artwork/")) {
      window.history.replaceState(null, "", "/");
    }
  }

  function focusArtwork(placement: CanvasArtworkPlacement, node: HTMLElement) {
    const viewport = viewportRef.current;
    const artwork = placement.artwork;
    setSelectedId(placement.artwork.id);
    setSelectedTileKey(placement.key);
    setFrameIndex(frameIndexForId(artwork.frameId));
    setIsComposing(false);
    setTitle(artwork.title);
    setDescription(artwork.description);
    setAuthor(artwork.attribution === "hopper style" ? "" : artwork.attribution);
    setFinalizeError(null);
    if (!viewport) return;

    const targetLeft = node.offsetLeft + node.offsetWidth / 2 - viewport.clientWidth / 2;
    const targetTop = node.offsetTop + node.offsetHeight / 2 - viewport.clientHeight / 2;

    // The focused overlay is fixed; we scroll the clicked canvas item underneath it first.
    scrollViewportTo(viewport, Math.max(0, targetLeft), Math.max(0, targetTop));

    const nextUrl = selectedArtworkUrl(artwork);
    if (nextUrl && nextUrl !== window.location.pathname) {
      if (artwork.published) {
        window.history.replaceState(null, "", nextUrl);
      } else {
        window.history.pushState(null, "", nextUrl);
      }
    }
  }

  function dismissOnboarding() {
    writeOnboardingDismissed();
    setIsOnboardingDismissed(true);
  }

  function dismissFirstVisitGuide() {
    writeOnboardingDismissed();
    setIsOnboardingDismissed(true);
    setShowFirstVisitGuide(false);
  }

  async function submitGeneration(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (isGenerating) return;

    if (!isPromptOpen) {
      setIsPromptOpen(true);
      setGenerationError(null);
      return;
    }

    const prompt = generationPrompt.trim();
    if (!prompt) {
      setGenerationError("Add a prompt first.");
      return;
    }

    const runName = crypto.randomUUID();
    setIsGenerating(true);
    setGenerationError(null);
    setGenerationStatus("Starting generation...");

    try {
      const spawnResponse = await fetch("/api/generate", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          [OWNER_TOKEN_HEADER]: ownerToken || readOwnerToken(),
        },
        body: JSON.stringify({ prompt, runName }),
      });
      const spawnPayload = await readJsonResponse<GenerateResponse>(spawnResponse);

      if (!spawnResponse.ok || spawnPayload.error) {
        throw new Error(spawnPayload.error ?? "Could not start generation.");
      }

      setGenerationStatus("Generating in Modal...");

      // Modal generation is async; keep polling while the visitor continues using the canvas.
      for (let attempt = 0; attempt < 180; attempt += 1) {
        await sleep(2500);
        if (attempt === 8) {
          setGenerationStatus("Still generating. You can keep browsing.");
        }
        if (attempt === 24) {
          setGenerationStatus("Warming the GPU. Almost there.");
        }
        const statusResponse = await fetch(
          `/api/generations/${spawnPayload.callId}?generationId=${encodeURIComponent(
            spawnPayload.generationId,
          )}`,
          { cache: "no-store" },
        );
        const statusPayload =
          await readJsonResponse<GenerationStatusResponse>(statusResponse);

        if (statusPayload.status === "pending") {
          continue;
        }

        if (statusPayload.status === "failed") {
          throw new Error(statusPayload.error ?? "Generation failed.");
        }

        setGenerationStatus("Image ready.");
        const generatedArtwork: OutputGalleryImage = {
          id: `draft-${spawnPayload.generationId}`,
          generationId: statusPayload.generationId ?? spawnPayload.generationId,
          slug: null,
          title: titleFromPrompt(prompt),
          description: "",
          attribution: "",
          frameId: "frameless",
          date: new Date().toISOString(),
          relativePath: "",
          imageUrl: statusPayload.imageUrl,
          previewUrl: statusPayload.previewUrl ?? null,
          prompt,
          published: false,
          isDraft: true,
          isLocked: false,
          shareUrl: `/generation/${statusPayload.generationId ?? spawnPayload.generationId}`,
        };

        setGeneratedArtworks((current) => [generatedArtwork, ...current]);
        setSelectedId(generatedArtwork.id);
        setSelectedTileKey(null);
        setFrameIndex(0);
        setIsComposing(false);
        setTitle(generatedArtwork.title);
        setDescription("");
        setAuthor("");
        setFinalizeError(null);
        setGenerationPrompt("");
        setIsPromptOpen(false);
        setGenerationStatus(null);
        window.history.pushState(null, "", `/generation/${generatedArtwork.generationId}`);
        showFrameSelectionTip();
        return;
      }

      throw new Error("Generation is still running. Try again in a moment.");
    } catch (error) {
      setGenerationError(error instanceof Error ? error.message : "Generation failed.");
      setGenerationStatus(null);
    } finally {
      setIsGenerating(false);
    }
  }

  function touchPointers() {
    return Array.from(activePointersRef.current.values()).filter(
      (pointer) => pointer.pointerType === "touch",
    );
  }

  function pointerDistance(
    first: { clientX: number; clientY: number },
    second: { clientX: number; clientY: number },
  ) {
    return Math.hypot(first.clientX - second.clientX, first.clientY - second.clientY);
  }

  function pointerMidpoint(
    first: { clientX: number; clientY: number },
    second: { clientX: number; clientY: number },
  ) {
    return {
      clientX: (first.clientX + second.clientX) / 2,
      clientY: (first.clientY + second.clientY) / 2,
    };
  }

  function startPinchZoom() {
    const pointers = touchPointers();
    if (pointers.length < 2) return false;

    const startDistance = pointerDistance(pointers[0], pointers[1]);
    if (startDistance <= 0) return false;

    pinchRef.current = {
      isPinching: true,
      startDistance,
      startZoom: canvasZoom,
    };
    dragRef.current.isDragging = false;
    return true;
  }

  function onCanvasWheel(event: WheelEvent<HTMLDivElement>) {
    if (!event.ctrlKey && !event.metaKey) return;

    event.preventDefault();
    const zoomMultiplier = Math.exp(-event.deltaY * 0.0025);
    updateCanvasZoom(canvasZoom * zoomMultiplier, {
      clientX: event.clientX,
      clientY: event.clientY,
    });
  }

  function onPointerDown(event: PointerEvent<HTMLDivElement>) {
    if (event.button !== 0) return;
    if (event.pointerType === "touch") {
      activePointersRef.current.set(event.pointerId, {
        clientX: event.clientX,
        clientY: event.clientY,
        pointerType: event.pointerType,
      });
    }

    if (event.pointerType === "touch" && activePointersRef.current.size >= 2) {
      event.currentTarget.setPointerCapture(event.pointerId);
      startPinchZoom();
      return;
    }

    if ((event.target as HTMLElement).closest(".canvas-artwork")) return;
    const viewport = viewportRef.current;
    if (!viewport) return;

    // Dragging empty canvas pans; artwork buttons keep normal clicks for focusing.
    dragRef.current = {
      pointerId: event.pointerId,
      isDragging: true,
      startX: event.clientX,
      startY: event.clientY,
      scrollLeft: viewport.scrollLeft,
      scrollTop: viewport.scrollTop,
    };
    viewport.setPointerCapture(event.pointerId);
  }

  function onPointerMove(event: PointerEvent<HTMLDivElement>) {
    const viewport = viewportRef.current;
    const drag = dragRef.current;
    if (event.pointerType === "touch" && activePointersRef.current.has(event.pointerId)) {
      activePointersRef.current.set(event.pointerId, {
        clientX: event.clientX,
        clientY: event.clientY,
        pointerType: event.pointerType,
      });

      const pointers = touchPointers();
      const pinch = pinchRef.current;
      if (pinch.isPinching && pointers.length >= 2) {
        event.preventDefault();
        const nextDistance = pointerDistance(pointers[0], pointers[1]);
        const midpoint = pointerMidpoint(pointers[0], pointers[1]);
        updateCanvasZoom((pinch.startZoom * nextDistance) / pinch.startDistance, midpoint);
        return;
      }
    }

    if (!viewport || !drag.isDragging || drag.pointerId !== event.pointerId) return;

    viewport.scrollLeft = drag.scrollLeft - (event.clientX - drag.startX);
    viewport.scrollTop = drag.scrollTop - (event.clientY - drag.startY);
  }

  function onPointerUp(event: PointerEvent<HTMLDivElement>) {
    const viewport = viewportRef.current;
    const drag = dragRef.current;
    const moved = Math.hypot(event.clientX - drag.startX, event.clientY - drag.startY);
    const wasPinching = pinchRef.current.isPinching;

    if (viewport?.hasPointerCapture(event.pointerId)) {
      viewport.releasePointerCapture(event.pointerId);
    }
    activePointersRef.current.delete(event.pointerId);
    if (touchPointers().length < 2) {
      pinchRef.current.isPinching = false;
    }
    dragRef.current.isDragging = false;

    if (
      selectedArtwork?.published &&
      !wasPinching &&
      drag.pointerId === event.pointerId &&
      moved < 6 &&
      !(event.target as HTMLElement).closest(".canvas-artwork")
    ) {
      clearSelectedArtwork();
    }
  }

  async function connectTwitter() {
    setIsTwitterConnectPending(true);
    try {
      const returnTo =
        selectedArtwork?.isDraft && selectedArtwork.generationId
          ? `/generation/${selectedArtwork.generationId}`
          : window.location.pathname;
      const response = await fetch("/api/auth/x/start", {
        method: "POST",
        headers: {
          "content-type": "application/json",
        },
        body: JSON.stringify({ returnTo }),
      });
      const payload = await readJsonResponse<{
        authUrl?: string;
        fallbackHandle?: string;
      }>(response);

      if (payload.authUrl) {
        window.location.assign(payload.authUrl);
        return;
      }

      setAuthor(payload.fallbackHandle ?? "@hopper_guest");
    } catch {
      setAuthor("@hopper_guest");
    } finally {
      setIsTwitterConnectPending(false);
    }
  }

  async function submitDraft(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    if (!selectedArtwork?.generationId || isFinalizing) return;

    const nextTitle = title.trim() || selectedArtwork.title || "Untitled";
    const nextDescription = description.trim();
    const nextAttribution = author.trim() || "anonymous";

    setIsFinalizing(true);
    setFinalizeError(null);

    try {
      const response = await fetch("/api/artworks/finalize", {
        method: "POST",
        headers: {
          "content-type": "application/json",
          [OWNER_TOKEN_HEADER]: ownerToken || readOwnerToken(),
        },
        body: JSON.stringify({
          generationId: selectedArtwork.generationId,
          title: nextTitle,
          description: nextDescription,
          attribution: nextAttribution,
          frameId: activeFrame.id,
        }),
      });
      const payload = await readJsonResponse<{
        artwork?: OutputGalleryImage;
        error?: string;
      }>(response);

      if (!response.ok || !payload.artwork) {
        throw new Error(payload.error ?? "Unable to finalize artwork.");
      }

      const lockedArtwork: OutputGalleryImage = {
        ...payload.artwork,
        relativePath: "",
        published: true,
        isDraft: false,
        isLocked: true,
        shareUrl: payload.artwork.shareUrl ?? `/artwork/${payload.artwork.id}`,
      };

      setGeneratedArtworks((current) =>
        current.map((artwork) =>
          artwork.id === selectedArtwork.id ? lockedArtwork : artwork,
        ),
      );
      setSelectedId(lockedArtwork.id);
      setSelectedTileKey(null);
      setFrameIndex(frameIndexForId(lockedArtwork.frameId));
      setIsComposing(false);

      if (lockedArtwork.shareUrl?.startsWith("/")) {
        window.history.replaceState(null, "", lockedArtwork.shareUrl);
      }
    } catch (error) {
      setFinalizeError(error instanceof Error ? error.message : "Unable to finalize artwork.");
    } finally {
      setIsFinalizing(false);
    }
  }

  return (
    <main className={`canvas-page ${selectedArtwork ? "is-focused" : ""}`}>
      <header
        className={cn("site-header", !isHeaderVisible && "is-hidden")}
        aria-label="Site header"
      >
        <div>
          <div className="site-brand-row">
            <Link href="/" className="site-brand">
              The Impressionist Museum
            </Link>
            <span className="site-image-count">
              {generatedImageCount} {generatedImageCount === 1 ? "image" : "images"} generated
            </span>
          </div>
          <span className="site-kicker">Generated archive</span>
        </div>
        <nav className="site-nav" aria-label="Primary navigation">
          <a href={PERSONAL_SITE_URL} target="_blank" rel="noreferrer">
            Josh Upadhyay
          </a>
          <Link href="/about">About</Link>
        </nav>
      </header>

      {showFirstVisitGuide ? (
        <div className="first-visit-scrim" role="presentation">
          <section
            className="first-visit-guide"
            role="dialog"
            aria-modal="true"
            aria-labelledby="first-visit-title"
          >
            <div className="first-visit-copy">
              <span>Welcome</span>
              <h2 id="first-visit-title">A quick way through the museum</h2>
              <ul>
                {FIRST_VISIT_GUIDE_ITEMS.map((item) => (
                  <li key={item}>{item}</li>
                ))}
              </ul>
            </div>
            <button type="button" onClick={dismissFirstVisitGuide}>
              Start exploring
            </button>
          </section>
        </div>
      ) : null}

      <div
        ref={viewportRef}
        className="infinite-viewport"
        onPointerDown={onPointerDown}
        onPointerMove={onPointerMove}
        onPointerUp={onPointerUp}
        onPointerCancel={onPointerUp}
        onScroll={updateVisibleChunks}
        onWheel={onCanvasWheel}
      >
        <section
          className="canvas-field"
          aria-label="Generated image canvas"
          style={
            {
              width: `${CANVAS_SIZE * canvasZoom}px`,
              height: `${CANVAS_SIZE * canvasZoom}px`,
              "--canvas-zoom": canvasZoom,
            } as CSSProperties
          }
        >
          {shouldShowOnboarding ? (
            <div
              className="canvas-artwork canvas-onboarding"
              style={{
                left: `${ONBOARDING_PLACEMENT.x}px`,
                top: `${ONBOARDING_PLACEMENT.y}px`,
              }}
              aria-label={ONBOARDING_MESSAGE}
            >
              <p className="onboarding-note">{ONBOARDING_MESSAGE}</p>
              <button
                type="button"
                className="onboarding-dismiss"
                onClick={dismissOnboarding}
                aria-label="Dismiss empty gallery note"
                title="Dismiss"
              >
                <span aria-hidden="true">×</span>
              </button>
            </div>
          ) : null}

          {canvasPlacements.map((placement) => {
            const artwork = placement.artwork;
            const isSelected = placement.key === selectedTileKey;
            const displayTitle = artwork.title || titleFromId(artwork.id);

            return (
              <button
                key={placement.key}
                type="button"
                className={cn(
                  "canvas-artwork",
                  isSelected && "is-selected",
                )}
                data-artwork-id={artwork.id}
                data-canvas-key={placement.key}
                style={{
                  left: `${placement.x * canvasZoom}px`,
                  top: `${placement.y * canvasZoom}px`,
                }}
                onClick={(event) => focusArtwork(placement, event.currentTarget)}
              >
                <span
                  className={cn(
                    "canvas-frame",
                    artwork.frameId !== "frameless" && "has-applied-frame",
                  )}
                >
                  <Image
                    src={artwork.previewUrl ?? artwork.imageUrl}
                    alt={artwork.title}
                    width={350}
                    height={350}
                    sizes="350px"
                    quality={70}
                    draggable={false}
                  />
                  {artwork.frameId !== "frameless" ? (
                    <span
                      key={artwork.frameId}
                      className={framePreviewClassName(artwork.frameId)}
                    />
                  ) : null}
                </span>
                <span className="canvas-label">
                  <strong>{displayTitle}</strong>
                  <span>{formatArtworkDate(artwork.date)}</span>
                </span>
              </button>
            );
          })}
        </section>
      </div>

      {showGenerationFrameTip ? (
        <div className="generation-frame-tip" role="status" aria-live="polite">
          Use the left and right arrow keys to choose a frame, then press Enter.
        </div>
      ) : null}

      {selectedArtwork ? (
        <aside
          className={cn(
            "focus-workflow",
            isDraftSelected && "is-framing",
            isDraftSelected && isComposing && "is-composing",
            !isDraftSelected && "is-viewing",
          )}
          onClick={isDraftSelected ? undefined : clearSelectedArtwork}
        >
          <div className="focus-viewer">
            <div className="focus-stage">
              {isDraftSelected ? (
                <div
                  className="frame-carousel"
                  aria-label="Frame selector"
                  onClick={(event) => event.stopPropagation()}
                >
                  <button
                    type="button"
                    className="frame-side frame-side-left"
                    onClick={() =>
                      setFrameIndex((current) => modulo(current - 1, FRAME_TONES.length))
                    }
                    aria-label={`${previousFrame.name} frame`}
                  >
                    <span className={framePreviewClassName(previousFrame.id)} />
                  </button>

                  <button
                    type="button"
                    className="frame-choice is-active"
                    onClick={() => setIsComposing(true)}
                    aria-label={`${activeFrame.name} frame`}
                  >
                    <span
                      className={cn(
                        "fixed-artwork-preview",
                        activeFrame.id !== "frameless" && "has-active-frame",
                      )}
                    >
                      <Image
                        src={selectedArtwork.imageUrl}
                        alt={selectedArtwork.title}
                        width={700}
                        height={700}
                        sizes="(max-width: 640px) 82vw, 680px"
                        quality={82}
                      />
                      <span key={activeFrame.id} className={framePreviewClassName(activeFrame.id)} />
                    </span>
                  </button>

                  <button
                    type="button"
                    className="frame-side frame-side-right"
                    onClick={() =>
                      setFrameIndex((current) => modulo(current + 1, FRAME_TONES.length))
                    }
                    aria-label={`${nextFrame.name} frame`}
                  >
                    <span className={framePreviewClassName(nextFrame.id)} />
                  </button>
                </div>
              ) : (
                <span
                  className={cn(
                    "fixed-artwork-preview locked-artwork-preview",
                    selectedArtwork.frameId !== "frameless" && "has-active-frame",
                  )}
                  onClick={(event) => event.stopPropagation()}
                >
                  <Image
                    src={selectedArtwork.imageUrl}
                    alt={selectedArtwork.title}
                    width={700}
                    height={700}
                    sizes="(max-width: 640px) 82vw, 680px"
                    quality={82}
                  />
                  <span
                    key={selectedArtwork.frameId}
                    className={framePreviewClassName(selectedArtwork.frameId)}
                  />
                </span>
              )}
              {isDraftSelected ? (
                <div className="frame-instruction">
                  <div className="frame-instruction-copy">
                    <p className={!isComposing && showFrameHint ? "" : "is-hidden"}>
                      Use the left and right arrow keys to choose a frame.
                    </p>
                    {!isComposing ? (
                      <p className="frame-instruction-note">
                        Pick a frame, then press Enter to add the label.
                      </p>
                    ) : null}
                  </div>
                  <strong>{activeFrame.name}</strong>
                </div>
              ) : null}
            </div>

            {isDraftSelected ? (
              <form
                className="museum-card"
                onSubmit={submitDraft}
                onClick={(event) => event.stopPropagation()}
              >
                <div className="museum-card-head">
                  <span>Details</span>
                  <button type="button" onClick={() => setIsComposing(false)}>
                    Back
                  </button>
                </div>

                <label>
                  <span>Title</span>
                  <input
                    value={title}
                    onChange={(event) => setTitle(event.target.value)}
                    placeholder={selectedArtwork.title}
                    maxLength={90}
                  />
                </label>

                <label>
                  <span>Description</span>
                  <textarea
                    value={description}
                    onChange={(event) => {
                      setDescription(event.target.value);
                      setFinalizeError(null);
                    }}
                    maxLength={100}
                    rows={2}
                  />
                </label>

                <label>
                  <span>By</span>
                  <div className="author-row">
                    <input
                      value={author}
                      onChange={(event) => setAuthor(event.target.value)}
                      placeholder="anonymous"
                      maxLength={40}
                    />
                    <button
                      type="button"
                      className="x-connect-button"
                      onClick={connectTwitter}
                      disabled={isTwitterConnectPending}
                      aria-label={
                        isAuthorSignedWithX ? "Sign your work with X" : "Connect X account"
                      }
                      title={isAuthorSignedWithX ? "Sign your work with X" : "Connect X account"}
                    >
                      {isTwitterConnectPending ? (
                        <span aria-hidden="true">...</span>
                      ) : (
                        <svg viewBox="0 0 24 24" aria-hidden="true">
                          <path
                            d="M13.8 10.5 21.1 2h-1.7l-6.3 7.4L8 2H2.2l7.7 11.1L2.2 22h1.7l6.7-7.8 5.4 7.8h5.8l-8-11.5Zm-2.4 2.8-.8-1.1L4.4 3.3h2.8l5 7.2.8 1.1 6.5 9.2h-2.8l-5.3-7.5Z"
                            fill="currentColor"
                          />
                        </svg>
                      )}
                    </button>
                  </div>
                </label>

                <div className="museum-card-foot">
                  <span className="metadata-note">{description.length}/100</span>
                  <button type="submit" disabled={isFinalizing}>
                    {isFinalizing ? "Saving" : "Save"}
                  </button>
                </div>

                {finalizeError ? <p className="saved-note error-note">{finalizeError}</p> : null}
              </form>
            ) : (
              <section
                className="museum-card viewing-card"
                aria-label="Artwork details"
                onClick={(event) => event.stopPropagation()}
              >
                <button
                  type="button"
                  className="museum-card-close"
                  onClick={clearSelectedArtwork}
                  aria-label="Close artwork details"
                  title="Close"
                >
                  <span className="close-mark" aria-hidden="true">
                    <span />
                    <span />
                  </span>
                  <span className="sr-only">Close</span>
                </button>

                <div className="museum-label-copy">
                  <span className="museum-card-eyebrow">Archive label</span>
                  <h2>{selectedArtwork.title}</h2>
                  <p className="museum-artist">
                    <ArtworkAttribution value={selectedArtwork.attribution} />
                  </p>
                  <p className="museum-date">{formatMuseumDate(selectedArtwork.date)}</p>
                  <p className="museum-description">{selectedArtwork.description}</p>
                </div>

                <div className="artwork-actions" aria-label="Artwork actions">
                  {selectedShareUrl ? (
                    <a
                      className="artwork-action artwork-action-primary"
                      href={selectedShareUrl}
                      target="_blank"
                      rel="noopener noreferrer"
                    >
                      <span className="x-action-mark" aria-hidden="true">
                        X
                      </span>
                      <span>Share</span>
                    </a>
                  ) : null}
                  <a
                    className="artwork-action artwork-action-icon"
                    href={downloadHref(selectedArtwork)}
                    download={downloadFilename(selectedArtwork)}
                    aria-label={`Download ${selectedArtwork.title}`}
                    title="Download"
                  >
                    <svg viewBox="0 0 24 24" aria-hidden="true">
                      <path
                        d="M12 3v11m0 0 4-4m-4 4-4-4M5 19h14"
                        fill="none"
                        stroke="currentColor"
                        strokeLinecap="round"
                        strokeLinejoin="round"
                        strokeWidth="1.8"
                      />
                    </svg>
                  </a>
                </div>
              </section>
            )}
          </div>
        </aside>
      ) : null}

      <form
        className={cn(
          "floating-generate",
          isPromptOpen && "is-open",
          selectedArtwork && "is-suppressed",
        )}
        onSubmit={submitGeneration}
      >
        <div className="floating-prompt" aria-hidden={!isPromptOpen}>
          <input
            value={generationPrompt}
            onChange={(event) => {
              setGenerationPrompt(event.target.value);
              setGenerationError(null);
            }}
            placeholder="Prompt your masterpiece"
            disabled={isGenerating}
            maxLength={240}
          />
          <div className="generation-feedback" aria-live="polite">
            {generationError ? <p>{generationError}</p> : null}
            {generationStatus ? <span>{generationStatus}</span> : null}
          </div>
        </div>
        <button
          type={isPromptOpen ? "submit" : "button"}
          className="generate-toggle"
          onClick={() => {
            if (!isPromptOpen) {
              setIsPromptOpen(true);
              setGenerationError(null);
            }
          }}
          disabled={isGenerating}
          aria-label={isGenerating ? "Generating image" : "Create image"}
          title={isGenerating ? "Generating image" : "Create image"}
        >
          {isGenerating ? <span className="loading-spinner" aria-hidden="true" /> : <span>+</span>}
        </button>
      </form>
    </main>
  );
}
